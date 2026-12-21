#include "Tunings.h"
#include "audio/choc_AudioFileFormat_WAV.h"
#include "audio/choc_SampleBuffers.h"
#include "containers/choc_Value.h"
#include "fmt/format.h"
#include "sst/basic-blocks/dsp/EllipticBlepOscillators.h"
#include "sst/basic-blocks/dsp/FastMath.h"
#include "synimage.h"
#include "text/choc_Files.h"
#include "text/choc_JSON.h"
#include "xap_breakpoint_envelope.h"
#include "xen_ambisonics.h"
#include <execution>
#include <fstream>
#include <random>
#include <span>
#include "imsyndsp.h"

struct ImageSynth
{
    static constexpr size_t blocksize = 128;
    struct Voice
    {
        WaveTableOscillator wtosc;
        double samplerate = 0.0;
        float outgain = 0.0f;
        bool active = false;
        float prior_azimuth_radians = 1000.0f;
        float prior_elevation_radians = 1000.0f;
        alignas(16) float ambicoeffs[64] = {0.0f};
        alignas(32) float output_buffer[blocksize * 65] = {0.0f};
        float *fm_input_buffer = nullptr;
        bool exp_fm = false;
        bool rendered_silence = false;
        ASREnvelope<blocksize> asr_env;
        int nonsilentblocks = 0;
        int ambicoeffchangecount = 0;
        void set_frequency(float hz, bool immediately) { wtosc.setFrequency(hz, immediately); }
        void reset(double sr, double ogain, double initphase, double risetime, double falltime)
        {
            samplerate = sr;
            wtosc.setSampleRate(samplerate);

            wtosc.fm_amount = 0.0f;

            wtosc.phase_ = initphase;

            outgain = ogain;
            // gainfilter.setRiseFall(sr, risetime, falltime);
            asr_env.reset(sr, risetime, falltime);
        }
        void process_block_to_owned_buffer(float gain, float oscmorph)
        {
            process_block(output_buffer, gain, oscmorph);
        }
        const float cut_th = xenakios::decibelsToGain(-72.0);

        void process_block(float *__restrict buffer, float gain, float oscmorph)
        {
            rendered_silence = true;
            float invsr = 1.0 / samplerate;
            int silence_counter = 0;
            wtosc.waveposlag.setTarget(oscmorph);
            float gate = gain > 0.0f;
            asr_env.process_block(gate, gain);
            if (asr_env.cur_state != ASREnvelope<blocksize>::S_IDLE)
            {
                rendered_silence = false;
                wtosc.exp_fm = exp_fm;
                for (int i = 0; i < blocksize; ++i)
                {
                    float envgain = asr_env.outputblock[i];
                    float s = 0.0f;
                    s = wtosc.step<false>(fm_input_buffer[i], 0.0f) * envgain;
                    buffer[i] = s;
                }
            }
        }
    };
    static constexpr size_t num_oscillators = 1024;
    alignas(32) std::array<Voice, num_oscillators> voices;
    Wavetable wt;
    Wavetable fm_wt;
    WaveTableOscillator fm_osc;
    int num_active_oscillators = 0;
    std::array<int, num_oscillators> oscillator_indices;
    Gray16Image volume_image{"Volume"};
    Gray16Image azimuth_image{"Azimuth"};
    Gray16Image elevation_image{"Elevation"};
    Gray16Image oscwave_image{"Oscillator waveform position"};
    Gray16Image fm_depth_image{"FM depth"};
    xenakios::Xoroshiro128Plus rng{7, 123457};

    double samplerate = 0.0;
    double phase = 0.0;
    double out_dur = 0.0;
    enum ImageTarget
    {
        IT_VOLUME,
        IT_AZIMUTH,
        IT_ELEVATION,
        IT_OSCWAVE,
        IT_FM_DEPTH
    };
    static std::string image_target_to_string(int i)
    {
        if (i == IT_VOLUME)
            return "Volume";
        if (i == IT_AZIMUTH)
            return "Azimuth";
        if (i == IT_ELEVATION)
            return "Elevation";
        if (i == IT_OSCWAVE)
            return "Wavetable Morph";
        if (i == IT_FM_DEPTH)
            return "FM Depth";
        return "Unknown";
    }
    void update_ambi_coeffs(int ambisonics_order_a, float azimuth_radians, float elevation_radians,
                            float *__restrict targetbuffer)
    {
        float x, y, z;
        sphericalToCartesian(azimuth_radians, elevation_radians, x, y, z);
        if (ambisonics_order == 1)
            SHEval1(x, y, z, targetbuffer);
        if (ambisonics_order == 2)
            SHEval2(x, y, z, targetbuffer);
        if (ambisonics_order == 3)
            SHEval3(x, y, z, targetbuffer);
        if (ambisonics_order == 4)
            SHEval4(x, y, z, targetbuffer);
        if (ambisonics_order == 5)
            SHEval5(x, y, z, targetbuffer);
        for (int ch = 0; ch < 64; ++ch)
            targetbuffer[ch] *= n3d2sn3d[ch];
    }
    void load_image_from_file(std::string path, int whichtarget)
    {
        if (!volume_image.is_valid() && whichtarget != IT_VOLUME)
            throw std::runtime_error("volume image must be set first to determine "
                                     "the number of oscillators needed");
        Gray16Image temp;
        try
        {
            load_png(path, temp);
        }
        catch (std::exception &ex)
        {
            std::cout << ex.what() << "\n";
            if (whichtarget == IT_VOLUME)
                throw std::runtime_error(fmt::format("main image {} could not be loaded", path));
        }
        if (!temp.is_valid())
        {
            if (num_active_oscillators == 0)
                throw std::runtime_error("number of oscillators is 0, should not have happened");
            std::cout << fmt::format("could not load image file : {} for parameter {}, "
                                     "substituting with all black image\n",
                                     path, image_target_to_string(whichtarget));
            temp.resize(volume_image.width, volume_image.height);
            temp.fill_all(0);
        }
        if (temp.width < 128 || temp.height < 128)
            throw std::runtime_error(
                std::format("image {} for parameter {} has an unreasonably small size {}x{}", path,
                            image_target_to_string(whichtarget), temp.width, temp.height));

        if (whichtarget == IT_VOLUME)
        {
            volume_image = temp;
            num_active_oscillators = temp.height;
            volume_image.normalize();
            // float maxlev = volume_image.max_value();
            // maxlev /= 65535;
            // maxlev = xenakios::decibelsToGain(maxlev);
            // std::cout << fmt::format("volume image maximum level {}\n", maxlev);
            return;
        }

        if (!(temp.width == volume_image.width && temp.height >= volume_image.height))
        {
            // temp = temp.rescaled(volume_image.width, volume_image.height);
            std::cout << fmt::format(
                "rescaled oscillator parameter {} image size from {}x{} to {}x{}\n",
                image_target_to_string(whichtarget), temp.width, temp.height, volume_image.width,
                volume_image.height);
        }
        if (whichtarget == IT_AZIMUTH)
        {
            azimuth_image = temp;
        }
        if (whichtarget == IT_ELEVATION)
        {
            elevation_image = temp;
        }
        if (whichtarget == IT_OSCWAVE)
        {
            oscwave_image = temp;
        }
        if (whichtarget == IT_FM_DEPTH)
        {
            fm_depth_image = temp;
        }
    }
    // create an image that approximately shows how the tuning and
    // other transformations affect the original image
    // it obviously isn't an actual audio spectrogram because this doesn't
    // take into account the oscillator waveform, amplitude modulation sidebands
    // etc
    /*
    juce::Image generate_quasi_spectrogram(Tunings::Tuning &tuning, double
    tuning_amount)
    {
        juce::Image result{juce::Image::ARGB, volume_image.getWidth(),
    volume_image.getHeight(), true}; int sh = volume_image.getHeight(); int
    nonblackcount = 0; juce::ColourGradient grad; grad.addColour(0.0,
    juce::Colours::red); grad.addColour(0.5, juce::Colours::yellow);
        grad.addColour(1.0, juce::Colours::green);
        for (int x = 0; x < volume_image.getWidth(); ++x)
        {
            for (int y = 0; y < sh; ++y)
            {
                auto pix = volume_image.getPixelAt(x, y);
                float bri = pix.getBrightness();
                if (bri > 0.0f)
                {
                    auto azipix = azimuth_image.getPixelAt(x, y);
                    auto azicolor =
    grad.getColourAtPosition(azipix.getBrightness()); azicolor =
    azicolor.withBrightness(bri);
                    ++nonblackcount;
                    double oscnorm = juce::jmap<double>(y, 0,
    num_active_oscillators - 1, 1.0, 0.0); oscnorm =
    y_to_pitch_map.getValueAtPosition(oscnorm); oscnorm = std::clamp(oscnorm,
    0.0, 1.0); double pitch = juce::jmap<double>(oscnorm, 0.0, 1.0,
    min_pitch_semitones, max_pitch_semitones); double qpitch =
    quantize_pitch_binary(tuning, pitch + 60.0, 1.0, 0) - 60.0; pitch = (1.0 -
    tuning_amount) * pitch + tuning_amount * qpitch; pitch =
    juce::jmap<float>(pitch, min_pitch_semitones, max_pitch_semitones, sh - 1, 0);
                    int yb = std::round(pitch);
                    result.setPixelAt(x, yb, azicolor);
                }
            }
        }
        std::cout << nonblackcount << " non black pixels found\n";
        return result;
    }
        */

    double center_frequency = default_middlec_hz;
    std::optional<double> harmseries_base_frequency;
    double min_pitch_semitones = -36.0;
    double transformed_min_pitch = -36.0;
    double max_pitch_semitones = 60.0;
    double transformed_max_pitch = 60.0;
    float prior_tuning_amount = -1.0f;
    Tunings::Tuning tuning;
    double phase_randomization = 1.0;
    bool exp_fm = false;
    double fm_depth_scaling = 1.0;

    double fm_osc_morph = 0.0;
    int ambisonics_order = 0;
    int num_out_chans = 0;
    float azimuth_offset = 0.0;
    float azi_scaling = 1.0f;
    xenakios::Envelope y_to_pitch_map;
    xenakios::Envelope y_to_volume_map;
    xenakios::Envelope fm_pitch_envelope;
    xenakios::Envelope tuning_amount_envelope;
    std::string wavetablepath;
    std::string fmwavetablepath;
    void load_to_wavetable(Wavetable &target, std::string wtpath)
    {
        if (!wtpath.empty())
        {
            try
            {
                target.load(wtpath);
                std::cout << "using wavetable " << wtpath << "\n";
            }
            catch (std::exception &ex)
            {
                std::cout << fmt::format("error loading wavetable file {}, using default "
                                         "wavetable with basic waveforms\n",
                                         wtpath);
            }
        }
        else
            std::cout << "no wavetable path given, using default wavetable with "
                         "basic waveforms\n";
    }
    void prepare(double sample_rate, int a_ambisonics_order, double outduration,
                 Tunings::Tuning &a_tuning, double risetime, double falltime)
    {
        tuning = a_tuning;
        fm_osc.wavetable = &fm_wt;
        fm_osc.setSampleRate(sample_rate);

        pstats.maxoscillators_used = 0;
        pstats.changedspatialcoordinates = 0;
        pstats.changedtuningcnt = 0;
        pstats.nonsilentvoiceblocks = 0;
        // std::cout << risetime << " " << falltime << "\n";
        if (num_active_oscillators == 0)
            throw std::runtime_error("prepare called before source image set");
        if (y_to_pitch_map.getNumPoints() == 0)
        {
            y_to_pitch_map.addPoint({0.0, 0.0});
            y_to_pitch_map.addPoint({1.0, 1.0});
        }
        if (y_to_volume_map.getNumPoints() == 0)
        {
            std::cout << "filled default y to volume map\n";
            y_to_volume_map.addPoint({0.0, 0.0});
            y_to_volume_map.addPoint({1.0, 0.0});
        }
        if (fm_pitch_envelope.getNumPoints() == 0)
        {
            fm_pitch_envelope.addPoint({0.0, 0.0});
        }
        if (tuning_amount_envelope.getNumPoints() == 0)
        {
            tuning_amount_envelope.addPoint({0.0, 0.0});
        }
        wt.setQuality(8);
        wt.reset();
        fm_wt.setQuality(8);
        fm_wt.reset();
        load_to_wavetable(wt, wavetablepath);
        load_to_wavetable(fm_wt, fmwavetablepath);
        std::cout << fmt::format("Main wavetable has {} waves\n", wt.getWaveCount());
        std::cout << fmt::format("FM wavetable has {} waves\n", fm_wt.getWaveCount());

        ambisonics_order = a_ambisonics_order;
        num_out_chans = ambisonicOrderNumChannels(ambisonics_order);
        std::iota(oscillator_indices.begin(), oscillator_indices.end(), 0);
        out_dur = outduration;
        samplerate = sample_rate;
        // transformed_min_pitch = std::numeric_limits<double>::max();
        // transformed_max_pitch = std::numeric_limits<double>::min();
        for (int i = 0; i < num_active_oscillators; ++i)
        {
            double hz = 440.0;
            double gaindb = 0.0;
            if (!harmseries_base_frequency)
            {
                double oscnorm =
                    xenakios::mapvalue<double>(i, 0, num_active_oscillators - 1, 1.0, 0.0);
                oscnorm = y_to_pitch_map.getValueAtPosition(oscnorm);
                oscnorm = std::clamp(oscnorm, 0.0, 1.0);
                gaindb = std::clamp(y_to_volume_map.getValueAtPosition(oscnorm), -96.0, 0.0);
            }
            else
            {
                hz = *harmseries_base_frequency +
                     *harmseries_base_frequency * ((num_active_oscillators - 1) - i);
                gaindb = xenakios::mapvalue<double>(i, 0, num_active_oscillators - 1, -48.0, 0.0);
                gaindb = std::clamp(gaindb, -96.0, 0.0);
                // std::cout << hz << " ";
            }
            update_ambi_coeffs(a_ambisonics_order, 0.0f, 0.0f, voices[i].ambicoeffs);
            double gain = xenakios::decibelsToGain(gaindb);
            voices[i].wtosc.wavetable = &wt;
            voices[i].exp_fm = exp_fm;
            voices[i].reset(samplerate, gain, rng.nextFloat() * phase_randomization, risetime,
                            falltime);
        }
        // std::cout << "\n";
    }
    struct ProcessingStatistics
    {
        int nonsilentvoiceblocks = 0;
        int changedspatialcoordinates = 0;
        int changedtuningcnt = 0;
        int maxoscillators_used = 0;
    };
    ProcessingStatistics pstats;
    void process_block(float **__restrict buffer)
    {
        for (auto &v : voices)
        {
            v.ambicoeffchangecount = 0;
            v.nonsilentblocks = 0;
        }
        double pos_seconds = phase / samplerate;
        double envpos = 1.0 / out_dur * pos_seconds;
        float tunamt = tuning_amount_envelope.getValueAtPosition(envpos);
        const float tunamt_th = 1.0 / 256;
        if (std::abs(prior_tuning_amount - tunamt) >= tunamt_th)
        {
            ++pstats.changedtuningcnt;
            prior_tuning_amount = tunamt;
            // we technically would not need to do the pitch quantization each time
            // here at the moment, but we may want to implement a different
            // scheme in the future where calculating and caching the quantized pitches
            // at prepare() might not be sufficient...
            for (int i = 0; i < num_active_oscillators; ++i)
            {
                double oscnorm =
                    xenakios::mapvalue<double>(i, 0, num_active_oscillators - 1, 1.0, 0.0);
                oscnorm = y_to_pitch_map.getValueAtPosition(oscnorm);
                oscnorm = std::clamp(oscnorm, 0.0, 1.0);
                double pitch = xenakios::mapvalue<double>(oscnorm, 0.0, 1.0, min_pitch_semitones,
                                                          max_pitch_semitones);
                double qpitch = quantize_pitch_binary(tuning, pitch + 60.0, 1.0, 0) - 60.0;
                pitch = (1.0 - tunamt) * pitch + tunamt * qpitch;

                float hz = center_frequency * std::pow(2.0, 1.0 / 12 * pitch);
                voices[i].set_frequency(hz, (int)phase == 0);
            }
        }
        alignas(16) float fmbuf[blocksize];
        alignas(16) float dummybuf[blocksize] = {0.0f};
        fm_osc.waveposlag.setTarget(fm_osc_morph);
        double fmpitch = fm_pitch_envelope.getValueAtPosition(1.0 / out_dur * pos_seconds);
        double fmhz = default_middlec_hz * std::pow(2.0, 1.0 / 12 * fmpitch);
        fm_osc.setFrequency(fmhz, false);
        fm_osc.process_block<blocksize>(fmbuf, dummybuf, dummybuf);

        alignas(32) float sumbuf[blocksize][64] = {0.0};
        int outdursamples = out_dur * samplerate;
        int imgcolumn = (double)volume_image.width / outdursamples * phase;
        phase += blocksize;
        int oscsused = 0;
        std::for_each(
            std::execution::par, oscillator_indices.begin(),
            oscillator_indices.begin() + num_active_oscillators, [&](std::size_t j) {
                float gain = volume_image.normalized_safe_zero(imgcolumn, j);
                gain = gain * gain;
                float oscmorph = oscwave_image.normalized_safe_zero(imgcolumn, j);
                voices[j].fm_input_buffer = fmbuf;
                float fmdep = fm_depth_image.normalized_safe_zero(imgcolumn, j);
                if (fm_depth_scaling < 0.0f)
                    fmdep = 1.0f - fmdep;
                // to be decided if we want the squaring here or not
                // fmdep = fmdep * fmdep;
                voices[j].wtosc.fm_amount = fmdep * std::abs(fm_depth_scaling);
                voices[j].process_block_to_owned_buffer(gain, oscmorph);
                if (!voices[j].rendered_silence)
                {
                    ++voices[j].nonsilentblocks;
                    float azimuth = azimuth_image.normalized_safe_zero(imgcolumn, j) * azi_scaling;
                    azimuth = xenakios::mapvalue<float>(azimuth, 0.0f, 1.0f, -180.0f, 180.0f);
                    azimuth = wrap_value_no_loop(-180.0f, azimuth + azimuth_offset, 180.0f);
                    azimuth = degreesToRadians(azimuth);
                    float elevation = elevation_image.normalized_safe_zero(imgcolumn, j);
                    elevation = xenakios::mapvalue<float>(elevation, 0.0f, 1.0f, -180.0f, 180.0f);
                    elevation = wrap_value_no_loop(-180.0f, elevation + 180.0f, 180.0f);
                    elevation = degreesToRadians(elevation);
                    constexpr float coord_threshold = 2 * M_PI / 512.0;
                    if (std::abs(voices[j].prior_azimuth_radians - azimuth) >= coord_threshold ||
                        std::abs(voices[j].prior_elevation_radians - elevation) >= coord_threshold)
                    {
                        ++voices[j].ambicoeffchangecount;
                        voices[j].prior_azimuth_radians = azimuth;
                        voices[j].prior_elevation_radians = elevation;
                        alignas(32) float updatedcoeffs[64];
                        update_ambi_coeffs(ambisonics_order, azimuth, elevation, updatedcoeffs);
                        float *__restrict oldcoeffs = voices[j].ambicoeffs;
                        float *__restrict vobuf = voices[j].output_buffer;
                        float vgain = voices[j].outgain;
                        for (int ch = 0; ch < num_out_chans; ++ch)
                        {
                            float step = (updatedcoeffs[ch] - oldcoeffs[ch]) / blocksize;
                            float a = oldcoeffs[ch];
                            for (int i = 0; i < blocksize; ++i)
                            {
                                vobuf[(ch + 1) * blocksize + i] = vobuf[i] * a * vgain;
                                a += step;
                            }
                        }
                        for (int ch = 0; ch < num_out_chans; ++ch)
                        {
                            oldcoeffs[ch] = updatedcoeffs[ch];
                        }
                    }
                    else
                    {
                        float vgain = voices[j].outgain;
                        float *__restrict acoefs = voices[j].ambicoeffs;
                        float *__restrict vobuf = voices[j].output_buffer;
                        for (int ch = 0; ch < num_out_chans; ++ch)
                        {
                            float a = acoefs[ch];
                            for (int i = 0; i < blocksize; ++i)
                            {
                                vobuf[(ch + 1) * blocksize + i] = vobuf[i] * a * vgain;
                            }
                        }
                    }
                }
            });
        for (int i = 0; i < blocksize; ++i)
            for (int ch = 0; ch < num_out_chans; ++ch)
                buffer[ch][i] = 0.0f;
        const float attengain = 1.0;
        for (int j = 0; j < num_active_oscillators; ++j)
        {
            if (!voices[j].rendered_silence)
            {
                ++oscsused;
                pstats.changedspatialcoordinates += voices[j].ambicoeffchangecount;
                pstats.nonsilentvoiceblocks += voices[j].nonsilentblocks;
                for (int ch = 0; ch < num_out_chans; ++ch)
                    for (int i = 0; i < blocksize; ++i)
                    {
                        buffer[ch][i] +=
                            attengain * voices[j].output_buffer[(ch + 1) * blocksize + i];
                    }
            }
        }
        pstats.maxoscillators_used = std::max(pstats.maxoscillators_used, oscsused);
    }
    ImageSynth() {}
};

inline xenakios::Envelope envelope_from_value(choc::value::ValueView state)
{
    xenakios::Envelope result;
    for (int i = 0; i < state.size(); ++i)
    {
        double x = state[i]["x"].getWithDefault(0.0);
        double y = state[i]["y"].getWithDefault(0.0);
        int s = state[i]["s"].getWithDefault(0);
        double p0 = state[i]["p0"].getWithDefault(0.0);
        p0 = std::clamp(p0, -1.0, 1.0);
        xenakios::EnvelopePoint pt{x, y, s, p0};
        result.addPoint(pt);
    }
    return result;
}

inline void setup_pitch_range(ImageSynth &syn, choc::value::ValueView state)
{
    constexpr double MIN_PITCH = -48.0;
    constexpr double MAX_PITCH = 72.0;
    constexpr double MIN_PITCH_RANGE = 1.0;

    syn.min_pitch_semitones =
        std::clamp(state["min_pitch_semitones"].getWithDefault(-36.0), MIN_PITCH, MAX_PITCH);

    syn.max_pitch_semitones =
        std::clamp(state["max_pitch_semitones"].getWithDefault(60.0), MIN_PITCH, MAX_PITCH);

    if (syn.min_pitch_semitones > syn.max_pitch_semitones)
        std::swap(syn.min_pitch_semitones, syn.max_pitch_semitones);

    if (syn.max_pitch_semitones - syn.min_pitch_semitones < MIN_PITCH_RANGE)
    {
        double center = (syn.min_pitch_semitones + syn.max_pitch_semitones) * 0.5;

        syn.min_pitch_semitones = center - MIN_PITCH_RANGE * 0.5;
        syn.max_pitch_semitones = center + MIN_PITCH_RANGE * 0.5;

        if (syn.min_pitch_semitones < MIN_PITCH)
        {
            syn.max_pitch_semitones += MIN_PITCH - syn.min_pitch_semitones;
            syn.min_pitch_semitones = MIN_PITCH;
        }

        if (syn.max_pitch_semitones > MAX_PITCH)
        {
            syn.min_pitch_semitones -= syn.max_pitch_semitones - MAX_PITCH;
            syn.max_pitch_semitones = MAX_PITCH;
        }
    }
}

struct RenderStatistics
{
    double totaltime = 0.0;
    double blocktimeavg = 0.0;
    double blocktimemedian = 0.0;
    double blocktimedev = 0.0;
    double minblocktime = 0.0;
    double maxblocktime = 0.0;
};

inline std::string to_string(const RenderStatistics &s)
{
    return fmt::format("avg {:.2f} seconds, {:.2f} minimum, {:.2f} maximum", s.blocktimeavg,
                       s.minblocktime, s.maxblocktime);
}

// Linearly-interpolated percentile (p in [0,1]) on a sorted vector.
// For p50 this matches the "average of two middle" definition of the median.
inline double percentile_sorted(const std::vector<long long> &v, double p)
{
    if (v.empty())
        return 0.0;
    if (v.size() == 1)
        return static_cast<double>(v[0]);
    double pos = p * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = static_cast<size_t>(std::ceil(pos));
    double frac = pos - static_cast<double>(lo);
    return static_cast<double>(v[lo]) * (1.0 - frac) + static_cast<double>(v[hi]) * frac;
}

inline RenderStatistics calculate_render_statistics(std::vector<long long> rendertimes)
{
    RenderStatistics result;
    if (rendertimes.empty())
        throw std::runtime_error("render times vector empty");

    std::sort(rendertimes.begin(), rendertimes.end());

    const size_t n = rendertimes.size();
    long long mint = rendertimes.front();
    long long maxt = rendertimes.back();
    double sum = 0.0;
    for (long long e : rendertimes)
        sum += static_cast<double>(e);
    const double mean = sum / static_cast<double>(n);

    // Proper median (average of two middle values for even n)
    double median;
    if (n % 2 == 1)
    {
        median = static_cast<double>(rendertimes[n / 2]);
    }
    else
    {
        median = 0.5 * (static_cast<double>(rendertimes[n / 2 - 1]) +
                        static_cast<double>(rendertimes[n / 2]));
    }

    // Sample standard deviation (Bessel's correction: / (n-1))
    double sq_sum = 0.0;
    for (long long e : rendertimes)
    {
        double d = static_cast<double>(e) - mean;
        sq_sum += d * d;
    }
    double stddev = (n > 1) ? std::sqrt(sq_sum / static_cast<double>(n - 1)) : 0.0;

    result.totaltime = sum / 1e6;
    result.blocktimeavg = mean / 1e6;
    result.blocktimemedian = median / 1e6;
    result.minblocktime = static_cast<double>(mint) / 1e6;
    result.maxblocktime = static_cast<double>(maxt) / 1e6;
    result.blocktimedev = stddev / 1e6;

    return result;
}

inline void render_image_synth(choc::value::ValueView state)
{
    double outdur = std::clamp(state["output_duration"].getWithDefault(1.0), 1.0, 120.0);
    double samplerate = state["samplerate"].getWithDefault(44100.0);
    int amborder = std::clamp(state["ambisonics_order"].getWithDefault(3), 1, 5);
    unsigned int numoutchans = ambisonicOrderNumChannels(amborder);
    std::string outfilename = state["output_filename"].getWithDefault("");
    std::string vol_image = state["main_image"].getWithDefault("");
    std::string azi_image = state["azimuth_image"].getWithDefault("");
    std::string elev_image = state["elevation_image"].getWithDefault("");
    std::string owave_image = state["oscwave_image"].getWithDefault("");
    std::string fm_depth_image = state["fm_depth_image"].getWithDefault("");
    std::string wtpath = state["wavetable_file"].getWithDefault("");
    double risetime = std::clamp(state["envelope_attack"].getWithDefault(0.01), 0.001, 1.0);
    double falltime = std::clamp(state["envelope_release"].getWithDefault(0.01), 0.001, 1.0);
    double tuning_amount = std::clamp(state["tuning_amount"].getWithDefault(0.00), 0.0, 1.0);

    double azi_offset = state["azimuth_offset_degrees"].getWithDefault(0.0);

    auto syn = std::make_unique<ImageSynth>();
    syn->azi_scaling = state["azimuth_scaling"].getWithDefault(1.0);
    syn->wavetablepath = wtpath;
    syn->exp_fm = state["exponential_fm"].getWithDefault(false);
    syn->fm_osc_morph = state["fm_oscillator_morph"].getWithDefault(0.0);
    syn->fm_depth_scaling = state["fm_depth_scaling"].getWithDefault(1.0);

    syn->center_frequency =
        std::clamp(state["center_frequency"].getWithDefault(default_middlec_hz), 100.0, 600.0);
    setup_pitch_range(*syn, state);

    syn->phase_randomization =
        std::clamp(state["phase_randomization"].getWithDefault(1.0), 0.0, 1.0);
    syn->azimuth_offset = azi_offset;
    if (state.hasObjectMember("y_to_pitch_mapping"))
    {
        auto ytopitchmap = state["y_to_pitch_mapping"];
        syn->y_to_pitch_map = envelope_from_value(ytopitchmap);
    }
    if (state.hasObjectMember("y_to_volume_mapping"))
    {
        auto ytovolhmap = state["y_to_volume_mapping"];
        syn->y_to_volume_map = envelope_from_value(ytovolhmap);
    }
    if (state.hasObjectMember("fm_pitch_envelope"))
    {
        syn->fm_pitch_envelope = envelope_from_value(state["fm_pitch_envelope"]);
    }
    if (state.hasObjectMember("tuning_amount_envelope"))
    {
        syn->tuning_amount_envelope = envelope_from_value(state["tuning_amount_envelope"]);
    }
    tuning_amount = std::clamp(tuning_amount, 0.0, 1.0);
    double sr = std::clamp(samplerate, 22050.0, 96000.0);
    double outlenseconds = std::clamp(outdur, 1.0, 60.0);
    risetime = std::clamp(risetime, 0.001, 1.0);
    falltime = std::clamp(falltime, 0.001, 1.0);
    int outlensamples = outlenseconds * sr;
    Tunings::Tuning tuning;
    if (!state.hasObjectMember("harmonic_series_base_frequency"))
    {
        std::string sclfile = state["scl_tuning"].getWithDefault("");
        tuning = Tunings::evenTemperament12NoteScale();
        if (!sclfile.empty())
        {
            auto scale = Tunings::readSCLFile(sclfile);
            tuning = Tunings::Tuning(scale);
        }
    }
    else
    {
        syn->harmseries_base_frequency =
            state["harmonic_series_base_frequency"].getWithDefault(16.0);
        std::cout << fmt::format(
            "using harmonic series for tuning, with fundamental frequency {} Hz\n",
            *syn->harmseries_base_frequency);
    }

    syn->load_image_from_file(vol_image, ImageSynth::IT_VOLUME);
    syn->load_image_from_file(azi_image, ImageSynth::IT_AZIMUTH);
    syn->load_image_from_file(elev_image, ImageSynth::IT_ELEVATION);
    syn->load_image_from_file(owave_image, ImageSynth::IT_OSCWAVE);
    syn->load_image_from_file(fm_depth_image, ImageSynth::IT_FM_DEPTH);
    syn->prepare(sr, amborder, outlenseconds, tuning, risetime, falltime);
    double centsperpixel =
        (syn->max_pitch_semitones - syn->min_pitch_semitones) / syn->volume_image.height * 100.0;
    float minhz = default_middlec_hz * std::pow(2.0, 1.0 / 12 * syn->transformed_min_pitch);
    float maxhz = default_middlec_hz * std::pow(2.0, 1.0 / 12 * syn->transformed_max_pitch);
    std::cout << std::format(
        "pitch range is {} ({:.2f} Hz) .. {} ({:.2f} Hz) , {:.1f} cents/vpixel\n",
        syn->transformed_min_pitch, minhz, syn->transformed_max_pitch, maxhz, centsperpixel);
    std::cout << fmt::format("{:.3f} seconds/hpixel, {:.1f} hpixels/second\n",
                             outlenseconds / syn->volume_image.width,
                             syn->volume_image.width / outlenseconds);
    if (state.hasObjectMember("output_spectrogram_filename"))
    {
        /*
        std::string fn = state["output_spectrogram_filename"].getWithDefault("");
        if (fn.empty())
            return;
        std::cout << "generating preview image " << fn << "\n";
        auto img = juce::Image(); // syn->generate_quasi_spectrogram(tuning,
        tuning_amount); juce::PNGImageFormat format; juce::File outfile(fn);
        outfile.deleteFile();
        auto ostream = outfile.createOutputStream();
        format.writeImageToStream(img, *ostream);
        */
    }
    choc::buffer::ChannelArrayBuffer<float> outbuffer{numoutchans, ImageSynth::blocksize};
    choc::audio::AudioFileProperties props;
    props.numChannels = numoutchans;
    props.sampleRate = sr;
    props.bitDepth = choc::audio::BitDepth::float32;
    choc::audio::WAVAudioFileFormat<true> wavformat;
    auto writer = wavformat.createWriter(outfilename, props);
    if (!writer)
    {
        throw std::runtime_error(
            fmt::format("could not create wav writer for file : {}", outfilename));
        return;
    }
    int outcounter = 0;
    std::vector<long long> rendertimes;
    rendertimes.reserve(outlensamples / ImageSynth::blocksize + 1);
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);

    while (outcounter < outlensamples)
    {
        if (outcounter / ImageSynth::blocksize % 128 == 0)
        {
            constexpr int barWidth = 50;
            double frac = static_cast<double>(outcounter) / outlensamples;
            frac = std::clamp(frac, 0.0, 1.0);
            if (frac > 0.88)
                frac = 1.0;
            int filled = static_cast<int>(frac * barWidth);

            std::cout << '[' << std::string(filled, '#') << std::string(barWidth - filled, ' ')
                      << "] " << static_cast<int>(frac * 100.0) << '%' << '\r' << std::flush;
        }
        auto start = std::chrono::high_resolution_clock::now();
        syn->process_block((float **)outbuffer.getView().data.channels);
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        rendertimes.push_back(duration.count());
        writer->appendFrames(outbuffer.getView());
        outcounter += ImageSynth::blocksize;
    }

    std::cout << "\n";
    auto stats = calculate_render_statistics(rendertimes);
    double rtratio = outlenseconds / stats.totaltime; // (duration.count() / 1000000.0);
    std::cout << fmt::format("render took {:.2f} seconds, {:.2f}x realtime\n", stats.totaltime,
                             rtratio);
    std::cout << fmt::format(
        "min {:.1f}ms, max {:.1f}ms, avg {:.1f}ms, median {:.1f}ms, sdev {:.1f}ms\n",
        stats.minblocktime * 1000, stats.maxblocktime * 1000, stats.blocktimeavg * 1000,
        stats.blocktimemedian * 1000, stats.blocktimedev * 1000);
    std::cout << fmt::format("{} non-silent voice blocks processed, changed "
                             "ambisonics coordinates {} times, {} tuning changes\n",
                             syn->pstats.nonsilentvoiceblocks,
                             syn->pstats.changedspatialcoordinates, syn->pstats.changedtuningcnt);
    std::cout << fmt::format("maximum active oscillator count {}\n",
                             syn->pstats.maxoscillators_used);
}

inline void render_image_synth_json_settings(std::string jsonpath)
{
    auto json = choc::file::loadFileAsString(jsonpath);
    auto state = choc::json::parse(json);
    render_image_synth(state);
    std::string jsonfilebackup = state["output_filename"].getWithDefault("");
    std::filesystem::path path(jsonfilebackup);
    path = path.replace_extension(".json");
    choc::file::replaceFileWithContent(path, json);
}

inline void test_ASR_envelop()
{
    float sr = 44100.0f;
    choc::audio::AudioFileProperties props;
    props.bitDepth = choc::audio::BitDepth::float32;
    props.numChannels = 1;
    props.sampleRate = sr;
    choc::audio::WAVAudioFileFormat<true> wavformat;
    auto writer = wavformat.createWriter(R"(C:\develop\nephos\build\asr_test01.wav)", props);
    float outlenseconds = 3.0;
    std::minstd_rand0 rng;
    std::uniform_real_distribution<float> gaindist{0.1f, 1.0f};
    const size_t blocksize = 128;
    std::vector<float> controldata;
    for (int j = 0; j < 2; ++j)
    {
        for (int i = 0; i < 10; ++i)
            controldata.push_back(0.0f);
        // for (int i = 0; i < 20; ++i)
        //     controldata.push_back(1.0f);
        for (int i = 0; i < 100; ++i)
            controldata.push_back(gaindist(rng));
        for (int i = 0; i < 100; ++i)
            controldata.push_back(0.0f);
    }
    choc::buffer::ChannelArrayBuffer<float> buf(1, blocksize);
    buf.clear();
    unsigned int outlen = blocksize * controldata.size();
    ASREnvelope<blocksize> env;
    env.reset(sr, 0.05, 0.1);

    sst::basic_blocks::dsp::EBApproxSin<> sino;
    sino.setSampleRate(sr);
    sino.setFrequency(1000.0);
    for (int j = 0; j < controldata.size(); ++j)
    {
        bool gate = controldata[j] > 0.0f;
        env.process_block(gate, controldata[j]);
        for (int i = 0; i < blocksize; ++i)
            buf.getSample(0, i) = sino.step() * env.outputblock[i] * 0.8;
        writer->appendFrames(buf.getView());
    }
}

template <bool UseMinBlep> inline void test_vcv_wavetable()
{
    sst::basic_blocks::dsp::EBApproxSin<> sinosc;
    Wavetable wt;
    wt.setQuality(8);

    try
    {
        wt.load(R"(C:\ProgramData\Surge XT\wavetables_3rdparty\Layzer\Morphs\Morph 6.wt)");
    }
    catch (std::exception &ex)
    {
        std::cout << "error loading wavetable file: " << ex.what()
                  << ", using default basic waveforms\n";
        wt.reset();
    }

    WaveTableOscillator osc;

    osc.wavetable = &wt;
    float sr = 44100.0;
    sinosc.setSampleRate(sr);
    sinosc.setFrequency(125.0);
    osc.setSampleRate(sr);

    choc::audio::AudioFileProperties props;
    props.bitDepth = choc::audio::BitDepth::float32;
    props.numChannels = 1;
    props.sampleRate = sr;
    choc::audio::WAVAudioFileFormat<true> wavformat;
    std::string outname = R"(C:\develop\nephos\build\wt_test04_withminblep.wav)";
    if constexpr (!UseMinBlep)
        outname = R"(C:\develop\nephos\build\wt_test04_nominblep_b.wav)";
    auto writer = wavformat.createWriter(outname, props);

    osc.exp_fm = true;
    float outlenseconds = 20.0;
    unsigned int outlen = sr * outlenseconds;

    xenakios::Envelope wave_env{
        {{0.0, 1.0}, {2.0, 1.0}, {5.0, 0.666}, {7.0, 0.666}, {10.0, 0.0}, {20.0, 1.0}}};
    xenakios::Envelope pitch_env{
        {{0.0, -24.0}, {5.0, -12.0}, {10.0, -24.0}, {19.0, -24.0}, {20.0, 60.0}}};
    xenakios::Envelope fmamtenv;
    fmamtenv.addPoint({0.0, 0.0});
    fmamtenv.addPoint({2.0, 0.0});
    fmamtenv.addPoint({6.0, 0.0});
    fmamtenv.addPoint({6.2, 4.0});
    fmamtenv.addPoint({6.4, 0.0});
    fmamtenv.addPoint({15.0, 1.0});
    fmamtenv.addPoint({17.0, 1.0});
    fmamtenv.addPoint({17.1, 4.0});
    fmamtenv.addPoint({17.2, 1.0});
    // fmamtenv.addPoint({30.0, 0.5});
    sst::basic_blocks::dsp::EBSaw<> syncsaw;
    syncsaw.setSampleRate(sr);
    syncsaw.setFrequency(256.0);
    constexpr size_t blocksize = 64;
    choc::buffer::ChannelArrayBuffer<float> buf(1, blocksize);
    buf.clear();
    float fmbuf[blocksize] = {0.0f};
    float syncbuf[blocksize] = {0.0f};
    auto start = std::chrono::high_resolution_clock::now();
    int outpos = 0;
    while (outpos < outlen)
    {
        float tpos = outpos / sr;
        osc.waveposlag.setTarget(wave_env.getValueAtPosition(tpos));
        float pitch = pitch_env.getValueAtPosition(tpos);
        osc.setFrequency(default_middlec_hz * std::pow(2.0, 1.0 / 12 * pitch), false);
        osc.fm_amount = fmamtenv.getValueAtPosition(tpos);
        for (int i = 0; i < blocksize; ++i)
        {
            fmbuf[i] = sinosc.step();
        }
        osc.process_block<blocksize>(buf.getView().getChannel(0).data.data, fmbuf, syncbuf);
        choc::buffer::applyGain(buf, 0.75);
        // buf.getSample(0, i) = osc.step<UseMinBlep>(fmsig, syncsig) * 0.75;

        // float fmsig = sinosc.step();
        // float syncsig = syncsaw.step();
        writer->appendFrames(buf.getView());
        outpos += blocksize;
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    double rtratio = outlenseconds / (duration.count() / 1000000.0);
    std::cout << "render took " << duration.count() / 1000000.0 << " seconds, " << rtratio
              << "x realtime\n";
}

inline void test_read_wt()
{
    std::ifstream infile(R"(C:\ProgramData\Surge XT\wavetables\Basic\Sine Octaves.wt)",
                         std::ios::binary);
    uint8_t magic[5] = {0};
    infile.read((char *)magic, 4);
    std::cout << magic << "\n";
    uint32_t framelen = 0;
    infile.read((char *)&framelen, 4);
    std::cout << framelen << "\n";
    uint16_t numframes = 0;
    infile.read((char *)&numframes, 2);
    std::cout << numframes << "\n";
    uint16_t flags = 0;
    infile.read((char *)&flags, 2);
    std::cout << flags << "\n";
    size_t count = numframes * framelen;
    std::vector<float> samples;
    samples.resize(count);
    for (size_t i = 0; i < count; ++i)
    {
        uint16_t raw = 0;
        infile.read((char *)&raw, 2);
        int16_t value = std::bit_cast<int16_t>(raw);
        samples[i] = float(value) / 32768.0f;
    }
}

inline void scan_wt_files()
{
    std::filesystem::recursive_directory_iterator it{R"(C:\ProgramData\Surge XT)"};
    Wavetable wt;
    int totalcount = 0;
    int invalidcount = 0;
    for (auto &f : it)
    {
        if (f.is_regular_file() && f.path().extension() == ".wt")
        {
            ++totalcount;
            try
            {
                wt.load_wt(f.path().string());
                std::cout << fmt::format("{},{},{}\n", f.path().string(), wt.getWaveCount(),
                                         wt.waveLen);
            }
            catch (std::exception &ex)
            {
                ++invalidcount;
            }
        }
    }
    // std::cout << totalcount << " .wt files total, " << invalidcount << "
    // incompatible ones\n";
}

inline void generate_wt_file(std::string outfilename, int wavecount, int wavelen, int startharm,
                             int numharmonics, float initial_level_db, float rwalkdev)
{
    std::vector<float> morphtable;
    morphtable.resize(wavelen);
    for (int i = 0; i < wavelen; ++i)
    {
        morphtable[i] = initial_level_db;
    }
    xenakios::Xoroshiro128Plus rng;

    std::vector<float> outputvec;
    outputvec.resize(wavecount * wavelen);
    int sampleindex = 0;
    int startharmonic = startharm;
    for (int i = 0; i < wavecount; ++i)
    {
        for (int j = 0; j < wavelen; ++j)
        {
            float s = morphtable[j] + rng.nextHypCos(0.0, rwalkdev);
            s = std::clamp(s, -24.0f, 0.0f);
            morphtable[j] = s;
        }
        for (int j = 0; j < wavelen; ++j)
        {
            float s = 0.0f;
            for (int k = startharmonic; k < startharmonic + numharmonics; ++k)
            {
                float hz = 1.0 + k;
                float x = std::sin(2 * M_PI / wavelen * j * hz);
                x *= xenakios::decibelsToGain(morphtable[k]);
                s += x;
            }
            outputvec[sampleindex] = std::clamp(s, -1.0f, 1.0f);
            ++sampleindex;
        }
    }
    float maxv = 0.0f;
    for (auto &e : outputvec)
    {
        maxv = std::max(maxv, std::abs(e));
    }
    if (maxv > 0)
    {
        for (auto &e : outputvec)
        {
            // e *= 1.0 / maxv;
        }
    }

    std::ofstream outstream(outfilename, std::ios::binary);
    outstream << "vawt";
    uint32_t templen = wavelen;
    outstream.write((char *)&templen, sizeof(templen));
    uint16_t tempcount = wavecount;
    outstream.write((char *)&tempcount, sizeof(tempcount));
    tempcount = 0;
    outstream.write((char *)&tempcount, sizeof(tempcount));
    for (int i = 0; i < wavecount * wavelen; ++i)
    {
        outstream.write((char *)&outputvec[i], sizeof(float));
    }
}

int main(int argc, char **argv)
{
    if (argc >= 2)
    {
        try
        {
            if (std::string(argv[1]) == "genwt")
            {
                std::string outfilename = argv[2];
                std::cout << fmt::format("generating {}\n", outfilename);
                int wavecount = std::stoi(argv[3]);
                int wavelen = std::stoi(argv[4]);
                int startharmonic = std::stoi(argv[5]);
                int numharms = std::stoi(argv[6]);
                float rwalkdev = std::stof(argv[7]);
                generate_wt_file(outfilename, wavecount, wavelen, startharmonic, numharms, -12.0f,
                                 rwalkdev);
                return 0;
            }
        }
        catch (std::exception &ex)
        {
            std::cout << ex.what() << "\n";
            return 1;
        }
    }

    // scan_wt_files();
    // test_read_wt();
    // return 0;
    // test_ASR_envelop();
    // test_vcv_wavetable<false>();
    // test_vcv_wavetable<true>();
    // return 0;
    if (argc >= 2)
    {
        try
        {
            render_image_synth_json_settings(argv[1]);
        }
        catch (std::exception &ex)
        {
            std::cout << fmt::format("error : {}", ex.what());
            return 1;
        }
        // std::string foo;
        // std::cin >> foo;
        return 0;
    }
    else
    {
        std::cout << "too few arguments, json configuration file must be provided\n";
        return 1;
    }
    return 0;
    // test_juce_file_native_handle();
    // test_spectral_descriptors();
}
