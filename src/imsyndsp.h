#pragma once

#include "vcv_wavetable/Wavetable.hpp"
#include "vcv_wavetable/minblep.hpp"
#include "sst/basic-blocks/dsp/FollowSlewAndSmooth.h"

static constexpr double default_middlec_hz = 261.6255653005986;

template <size_t BLOCKSIZE> struct ASREnvelope
{
    enum STATE
    {
        S_IDLE,
        S_ATTACK,
        S_SUSTAIN,
        S_RELEASE
    };
    alignas(16) float outputblock[BLOCKSIZE];
    STATE cur_state = S_IDLE;
    float cur_value = 0.0f;
    float step = 0.0f;
    float sr = 0.0f;
    float attack = 0.0f;
    float release = 0.0f;
    sst::basic_blocks::dsp::OnePoleLag<float, true> sus_gainlag;
    void reset(float samplerate, float attack_seconds, float release_seconds)
    {
        sus_gainlag.setRateInMilliseconds(20.0, samplerate, 1.0);
        sus_gainlag.snapTo(1.0f);
        attack = attack_seconds;
        release = release_seconds;
        sr = samplerate;
        for (int i = 0; i < BLOCKSIZE; ++i)
            outputblock[i] = 0.0f;
    }
    void process_block(float gate, float sustainlevel)
    {
        if (cur_state == S_IDLE && gate < 0.5f)
        {
            for (int i = 0; i < BLOCKSIZE; ++i)
                outputblock[i] = 0.0f;
            return;
        }
        sus_gainlag.setTarget(sustainlevel);
        if (gate >= 0.5f && cur_state == S_IDLE)
        {
            cur_state = S_ATTACK;
            step = 1.0f / (attack * sr);
            cur_value = 0.0f;
        }
        if (cur_state == S_SUSTAIN && gate < 0.5f)
        {
            cur_state = S_RELEASE;
            step = -1.0f / (release * sr);
        }
        if (cur_state == S_RELEASE && gate >= 0.5f)
        {
            cur_state = S_ATTACK;
            step = (1.0f - cur_value) / (attack * sr);
        }
        if (cur_state == S_ATTACK && gate < 0.5f)
        {
            cur_state = S_RELEASE;
            step = -cur_value / (release * sr);
        }
        for (int i = 0; i < BLOCKSIZE; ++i)
        {
            outputblock[i] = cur_value * sus_gainlag.getValue();
            if (cur_state == S_SUSTAIN || cur_state == S_ATTACK)
                sus_gainlag.process();
            cur_value += step;
            if (cur_state == S_ATTACK && cur_value >= 1.0f)
            {
                cur_state = S_SUSTAIN;
                cur_value = 1.0f;
                step = 0.0f;
            }
            if (cur_state == S_RELEASE && cur_value <= 0.0f)
            {
                cur_state = S_IDLE;
                step = 0.0f;
                cur_value = 0.0f;
                sus_gainlag.snapTo(0.0);
            }
            /*
            if (cur_state == S_SUSTAIN)
            {
                step = 0.0f;
                cur_value = 1.0f;
            }
            */
        }
    }
};

struct WaveTableOscillator
{
    Wavetable *wavetable = nullptr;
    rack::dsp::MinBlepGenerator<16, 16, float> syncMinBlep;
    sst::basic_blocks::dsp::OnePoleLag<float, true> waveposlag;
    sst::basic_blocks::dsp::OnePoleLag<float, true> freqlag;
    WaveTableOscillator() {}
    float getWave(float index, float pos, float octave)
    {
        // Get wave indexes
        float indexF = index - std::trunc(index);
        size_t index0 = std::trunc(index);
        size_t index1 = (index0 + 1) % (wavetable->waveLen * wavetable->quality);
        // Get position indexes
        float posF = pos - std::trunc(pos);
        size_t pos0 = std::trunc(pos);
        size_t pos1 = pos0 + 1;
        // Get octave index
        // float octaveF = octave - std::trunc(octave);
        size_t octave0 = std::trunc(octave);
        octave0 = std::min(octave0, wavetable->octaves - 1);
        // size_t octave1 = octave0 + 1;

        // Linearly interpolate wave index
        float out = rack::math::crossfade(wavetable->interpolatedAt(octave0, pos0, index0),
                                          wavetable->interpolatedAt(octave0, pos0, index1), indexF);
        // Interpolate octave
        // if (octaveF > 0.f && octave1 < wavetable.octaves) {
        // 	float out1 = crossfade(wavetable.interpolatedAt(octave1, pos0, index0),
        // wavetable.interpolatedAt(octave1, pos0, index1), indexF); 	out =
        // crossfade(out, out1, octaveF);
        // }
        // Linearly interpolate position if needed
        if (posF > 0.f)
        {
            float out1 =
                rack::math::crossfade(wavetable->interpolatedAt(octave0, pos1, index0),
                                      wavetable->interpolatedAt(octave0, pos1, index1), indexF);
            // Interpolate octave
            // if (octaveF > 0.f && octave1 < wavetable.octaves) {
            // 	float out2 = crossfade(wavetable.interpolatedAt(octave1, pos1,
            // index0), wavetable.interpolatedAt(octave1, pos1, index1), indexF);
            // out1 = crossfade(out1, out2, octaveF);
            // }
            out = rack::math::crossfade(out, out1, posF);
        }
        return out;
    }

    float fm_amount = 0.0f;

    double sr = 0.0f;
    double invsr = 0.0f;
    float phase_ = 0.0f;
    void setFrequency(float hz, bool immediately)
    {
        if (immediately)
            freqlag.snapTo(hz);
        else
            freqlag.setTarget(hz);
    }
    void setSampleRate(float hz)
    {
        sr = hz;
        invsr = 1.0 / hz;
        waveposlag.setRateInMilliseconds(10.0, sr, 1.0);
        waveposlag.snapTo(0.0f);
        freqlag.setRateInMilliseconds(10.0, sr, 1.0);
        freqlag.snapTo(1.0);
    }
    bool exp_fm = false;
    template <size_t BlockSize>
    void process_block(float *__restrict outputblock, float *__restrict fm_input,
                       float *__restrict sync_input)
    {
        int waveCount = wavetable->getWaveCount();
        for (size_t i = 0; i < BlockSize; ++i)
        {
            float freq = freqlag.getValue();
            freqlag.process();
            float fm_freq = freq;
            if (exp_fm)
            {
                fm_freq = freq * exp2_taylor5(fm_amount * fm_input[i]);
            }
            else
            {
                fm_freq = freq + default_middlec_hz * fm_amount * fm_input[i];
            }
            // don't go over Nyquist
            fm_freq = std::min<float>(fm_freq, sr / 2.0f);
            float phase = phase_;
            // Delta phase can be negative
            float deltaPhase = fm_freq * invsr * 1.0f;
            phase += deltaPhase;
            // Wrap phase
            phase -= std::floor(phase);
            phase_ = phase;
            float index = phase * wavetable->waveLen * wavetable->quality;
            float octave = std::log2(sr / 2 / fm_freq);
            // Get wavetable position, scaled from 0 to (waveCount - 1)
            float pos = waveposlag.getValue();
            waveposlag.process();
            pos = std::clamp(pos, 0.0f, 1.0f);
            pos *= (waveCount - 1);
            outputblock[i] = getWave(index, pos, octave);
        }
    }
    template <bool UseMinBLEP> float step(float fm_input, float sync_input)
    {
        float freq = freqlag.getValue();
        freqlag.process();
        float fm_freq = freq;
        if (exp_fm)
        {
            fm_freq = freq * exp2_taylor5(fm_amount * fm_input);
        }
        else
        {
            fm_freq = freq + default_middlec_hz * fm_amount * fm_input;
        }

        fm_freq = std::min<float>(fm_freq, sr / 2.0f);
        float phase = phase_;
        // Delta phase can be negative
        float deltaPhase = fm_freq * invsr * 1.0f;
        phase += deltaPhase;
        // Wrap phase
        phase -= std::floor(phase);
        phase_ = phase;
        float index = phase * wavetable->waveLen * wavetable->quality;
        float octave = std::log2(sr / 2 / fm_freq);
        // Get wavetable position, scaled from 0 to (waveCount - 1)
        float pos = waveposlag.getValue();
        waveposlag.process();
        // pos = simd::clamp(pos);
        int waveCount = wavetable->getWaveCount();
        pos *= (waveCount - 1);

        // if (c == 0)
        //     lastPos = pos[0];

        // Get wave output serially
        int ccs = 0; // std::min(4, channels - c);
        float out = getWave(index, pos, octave);
        if constexpr (UseMinBLEP)
            out += syncMinBlep.process();
        return out;
    }
};

template <typename T> inline T wrap_value_no_loop(const T minval, const T val, const T maxval)
{
    assert(maxval > minval);
    const T range = maxval - minval;

    // Normalize val into [0, range)
    T temp = std::fmod(val - minval, range);
    if (temp < T(0))
        temp += range;

    return minval + temp;
}

inline double quantize_pitch_binary(Tunings::Tuning &tuning, double sourcepitch, double threshold,
                                    int tuning_offset)
{
    auto pitchAt = [&](int i) { return tuning.logScaledFrequencyForMidiNote(i) * 12.0; };

    constexpr int firstNote = -256;
    constexpr int lastNote = 255;

    int lo = firstNote;
    int hi = lastNote + 1; // exclusive

    while (lo < hi)
    {
        const int mid = lo + (hi - lo) / 2;

        if (pitchAt(mid) < sourcepitch)
            lo = mid + 1;
        else
            hi = mid;
    }

    if (lo <= firstNote)
        return pitchAt(firstNote);

    if (lo > lastNote)
        return pitchAt(lastNote);

    const double higher = pitchAt(lo);
    const double lower = pitchAt(lo - 1);
    const double interval = higher - lower;

    // Normalized position within the interval: [0, 1].
    const double position = (sourcepitch - lower) / interval;

    // Quantize only near either grid point.
    const double halfThreshold = threshold * 0.5;

    if (position < halfThreshold)
        return lower;

    if (position > 1.0 - halfThreshold)
        return higher;

    return sourcepitch;
}
