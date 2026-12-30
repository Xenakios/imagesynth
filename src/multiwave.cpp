#include "audio/choc_AudioFileFormat_WAV.h"
#include "audio/choc_SampleBuffers.h"
#include <vector>
#include <array>
#include "fmt/format.h"
#include "synimage.h"
#include "sst/filters/BiquadFilter.h"

struct TripleOverView
{
    static float note_to_pitch_ignoring_tuning(float p)
    {
        return 440.0 * std::pow(2.0, 1.0 / 12 * (p - 9));
    }
    double dsamplerate_inv = 0.0f;
    struct Item
    {
        float gain = 0.0f;
        float lowbandgain = 0.0f;
        float midbandgain = 0.0f;
        float highbandgain = 0.0f;
        float percentages[3] = {};
    };
    std::array<sst::filters::Biquad::BiquadFilter<TripleOverView, 128>, 3> filters;

    std::vector<Item> analysis_items;
    std::vector<float> history;
    int blocksize = 256;
    float globalpeak = 0.0f;
    TripleOverView(int bsize, double samplerate) : filters{this, this, this}, blocksize(bsize)
    {
        dsamplerate_inv = 1.0 / samplerate;
        analysis_items.reserve(256);
        history.reserve(bsize);
        for (auto &f : filters)
            f.coeff_instantize();
        filters[0].coeff_LP(filters[0].calc_omega_from_Hz(250.0), filters[0].calc_v1_Q(0.0));
        filters[1].coeff_BP(filters[1].calc_omega_from_Hz(1000.0), filters[1].calc_v1_Q(0.0));
        filters[2].coeff_HP(filters[2].calc_omega_from_Hz(5000.0), filters[2].calc_v1_Q(0.0));
    }
    [[nodiscard]] Item perform_analysis()
    {
        Item result;
        float maxpeak = 0.0f;
        float maxlow = 0.0f;
        float maxmid = 0.0f;
        float maxhigh = 0.0f;
        double rms_sum = 0.0;
        for (int i = 0; i < history.size(); ++i)
        {
            float sample = history[i];
            rms_sum += sample * sample;
            maxpeak = std::max(maxpeak, std::abs(sample));
            float lowpassed = filters[0].process_sample(sample);
            maxlow = std::max(std::abs(lowpassed), maxlow);
            float bandpassed = filters[1].process_sample(sample);
            maxmid = std::max(std::abs(bandpassed), maxmid);
            float hipassed = filters[2].process_sample(sample);
            maxhigh = std::max(std::abs(hipassed), maxhigh);
        }
        globalpeak = std::max(globalpeak, maxpeak);
        float sum = maxlow + maxmid + maxhigh;
        float scaler = sum > 0.0f ? 1.0f / sum : 0.0f;
        result.percentages[0] = scaler * maxlow;
        result.percentages[1] = scaler * maxmid;
        result.percentages[2] = scaler * maxhigh;
        result.gain = maxpeak; //std::sqrt(rms_sum / blocksize);
        result.lowbandgain = maxlow;
        result.midbandgain = maxmid;
        result.highbandgain = maxhigh;
        return result;
    }
    void reset()
    {
        globalpeak = 0.0f;
        history.clear();
        analysis_items.clear();
        for (auto &f : filters)
            f.suspend();
    }
    void push(choc::buffer::ChannelArrayView<float> buffer)
    {
        for (int i = 0; i < buffer.getNumFrames(); ++i)
        {
            history.push_back(buffer.getSample(0, i));
            if (history.size() == blocksize)
            {
                auto it = perform_analysis();
                analysis_items.push_back(it);
                history.clear();
            }
        }
    }
    void finalize()
    {
        if (history.size() == blocksize)
            return;
        int remaining = blocksize - history.size();
        for (int i = 0; i < remaining; ++i)
        {
            history.push_back(0.0f);
        }
        auto it = perform_analysis();
        analysis_items.push_back(it);
    }
};

inline void testmultiwave(std::string wavpath)
{
    choc::audio::WAVAudioFileFormat<false> format;
    auto reader = format.createReader(wavpath);
    if (!reader)
        throw std::runtime_error("could not open audio file");
    if (reader->getProperties().numChannels != 1)
        throw std::runtime_error("only mono files supported now");
    TripleOverView ov{256, reader->getProperties().sampleRate};
    auto numframes = reader->getProperties().numFrames;
    choc::buffer::ChannelArrayBuffer<float> buffer{1, (unsigned int)numframes};
    reader->readFrames(0, buffer.getView());
    ov.push(buffer.getView());
    ov.finalize();
    float gainscaler = ov.globalpeak > 0.0f ? 0.99 / ov.globalpeak : 1.0f;
    fmt::println("{} analysis items, {} samples in history", ov.analysis_items.size(),
                 ov.history.size());
    Gray16Image img;
    int peakh = 768;
    img.resize(ov.analysis_items.size(), peakh);
    int laneh = peakh / 3;
    for (int x = 0; x < ov.analysis_items.size(); ++x)
    {
        float spans[3];
        float s = 0.0f;
        for (int i = 0; i < 3; ++i)
        {
            s += ov.analysis_items[x].percentages[i];
            spans[i] = s;
        }
        int sumlevel = peakh * ov.analysis_items[x].gain * gainscaler;
        int offy = peakh - sumlevel;
        for (int y = 0; y < sumlevel; ++y)
        {
            float normy = 1.0 / sumlevel * y;
            if (normy >= 0.0f && normy < spans[0])
                img.set_pixel_safe(x, peakh - y, 10000);
            else if (normy >= spans[0] && normy < spans[1])
                img.set_pixel_safe(x, peakh - y, 32768);
            else if (normy >= spans[1] && normy <= 1.0f)
                img.set_pixel_safe(x, peakh - y, 65535);
        }
    }
    save_gray16_png(img,
                    R"(C:\MusicAudio\sourcesamples\test_signals\sweeps_blick\audio_overview.png)");
}

int main(int argc, char **argv)
{
    if (argc > 1)
    {
        try
        {
            testmultiwave(argv[1]);
        }
        catch (std::exception &ex)
        {
            fmt::println("{}", ex.what());
        }
    }

    return 0;
}