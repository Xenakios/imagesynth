#pragma once
#include "audio/choc_SampleBuffers.h"
#include "sst/filters/BiquadFilter.h"
#include <vector>
#include <array>

struct MultiBandAudioThumbNail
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
    std::array<sst::filters::Biquad::BiquadFilter<MultiBandAudioThumbNail, 128>, 3> filters;

  private:
    std::vector<Item> analysis_items;

  public:
    size_t analysis_items_count() const { return analysis_items.size(); }
    Item get_analysis_frame(int index)
    {
        if (index < 0)
            return analysis_items.front();
        if (index >= analysis_items.size())
            return analysis_items.back();
        return analysis_items[index];
    }
    std::vector<float> history;
    int blocksize = 256;
    float globalpeak = 0.0f;
    MultiBandAudioThumbNail(int bsize, double samplerate, float locut, float midcut, float hicut)
        : filters{this, this, this}, blocksize(bsize)
    {
        dsamplerate_inv = 1.0 / samplerate;
        analysis_items.reserve(256);
        history.reserve(bsize);
        for (auto &f : filters)
            f.coeff_instantize();
        reset(locut,midcut,hicut);
        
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
        result.gain = maxpeak; // std::sqrt(rms_sum / blocksize);
        result.lowbandgain = maxlow;
        result.midbandgain = maxmid;
        result.highbandgain = maxhigh;
        return result;
    }
    void reset(float locut, float midcut, float hicut)
    {
        globalpeak = 0.0f;
        history.clear();
        analysis_items.clear();
        for (auto &f : filters)
            f.suspend();
        filters[0].coeff_LP(filters[0].calc_omega_from_Hz(locut), filters[0].calc_v1_Q(0.0));
        filters[1].coeff_BP(filters[1].calc_omega_from_Hz(midcut), filters[1].calc_v1_Q(0.0));
        filters[2].coeff_HP(filters[2].calc_omega_from_Hz(hicut), filters[2].calc_v1_Q(0.0));
    }
    void push(choc::buffer::ChannelArrayView<float> buffer)
    {
        auto nch = buffer.getNumChannels();
        float scaler = 1.0f / nch;
        for (int i = 0; i < buffer.getNumFrames(); ++i)
        {
            float chansum = 0.0f;
            for (int chan = 0; chan < nch; ++chan)
                chansum += buffer.getSample(chan, i);
            chansum *= scaler;
            history.push_back(chansum);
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
