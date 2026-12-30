#include "audio/choc_AudioFileFormat_WAV.h"
#include "audio/choc_SampleBuffers.h"
#include <vector>
#include "fmt/format.h"
#include "synimage.h"

struct TripleOverView
{
    struct Item
    {
        float gain = 0.0f;
        float lowbandgain = 0.0f;
        float midbandgain = 0.0f;
        float highbandgain = 0.0f;
    };
    std::vector<Item> analysis_items;
    std::vector<float> history;
    int blocksize = 256;
    int pos = 0;
    TripleOverView(int bsize) : blocksize(bsize)
    {
        analysis_items.reserve(256);
        history.reserve(bsize);
    }
    [[nodiscard]] Item perform_analysis()
    {
        Item result;
        float maxpeak = 0.0f;
        for (int i = 0; i < history.size(); ++i)
        {
            maxpeak = std::max(std::abs(history[i]), maxpeak);
        }
        result.gain = maxpeak;
        return result;
    }
    void reset()
    {
        history.clear();
        analysis_items.clear();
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

inline void testmultiwave()
{
    TripleOverView ov{256};
    choc::audio::WAVAudioFileFormat<false> format;
    auto reader = format.createReader(R"(C:\MusicAudio\sourcesamples\_count.wav)");
    if (!reader)
        throw std::runtime_error("could not open audio file");
    if (reader->getProperties().numChannels != 1)
        throw std::runtime_error("only mono files supported now");
    auto numframes = reader->getProperties().numFrames;
    choc::buffer::ChannelArrayBuffer<float> buffer{1, (unsigned int)numframes};
    reader->readFrames(0, buffer.getView());
    ov.push(buffer.getView());
    ov.finalize();
    fmt::println("{} analysis items, {} samples in history", ov.analysis_items.size(),
                 ov.history.size());
    Gray16Image img;
    img.resize(ov.analysis_items.size(), 768);
    for (int x = 0; x < ov.analysis_items.size(); ++x)
    {
        int peakh = ov.analysis_items[x].gain * 768;
        for (int y = 0; y < peakh; ++y)
        {
            img.set_pixel_safe(x, 768-y, 65535);
        }
    }
    save_gray16_png(img,
                    R"(C:\MusicAudio\sourcesamples\test_signals\sweeps_blick\audio_overview.png)");
}

int main()
{
    testmultiwave();
    return 0;
}