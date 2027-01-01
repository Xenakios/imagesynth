#include "audio/choc_AudioFileFormat_WAV.h"
#include "audio/choc_SampleBuffers.h"
#include <vector>
#include <array>
#include "fmt/format.h"
#include "synimage.h"
#include "sst/filters/BiquadFilter.h"
#include "xap_utils.h"
#include "multibandthumb.h"
#define cimg_use_png
#define cimg_verbosity 1
#include "CImg.h"

template <typename ImgType>
inline void set_pixel_safe(ImgType &img, uint32_t x, uint32_t y, uint16_t red, uint16_t green,
                           uint16_t blue)
{
    if (x < img.width() && y < img.height())
    {
        img(x, y, 0) = red;
        img(x, y, 1) = green;
        img(x, y, 2) = blue;
    }
}

const uint16_t color_red[] = {65535, 0, 0};
const uint16_t color_green[] = {0, 65535, 0};
const uint16_t color_cyan[] = {0, 65535, 65535};
const uint16_t color_yellow[] = {65535, 65535, 0};
const uint16_t color_blue[] = {0, 0, 65535};
const uint16_t color_white[] = {65535, 65535, 65535};
const uint16_t color_black[] = {0, 0, 0};
const uint16_t color_gray[] = {32768, 32768, 32768};

inline std::array<uint16_t, 3> make_gray(float level)
{
    return {(uint16_t)(65535 * level), (uint16_t)(65535 * level), (uint16_t)(65535 * level)};
}

inline void testmultiwave(std::string wavpath, std::array<float, 3> cutoffs)
{
    choc::audio::WAVAudioFileFormat<false> format;
    auto reader = format.createReader(wavpath);
    if (!reader)
        throw std::runtime_error("could not open audio file");
    MultiBandAudioThumbNail ov{256, reader->getProperties().sampleRate, cutoffs[0], cutoffs[1], cutoffs[2]};
    auto numframes = reader->getProperties().numFrames;
    choc::buffer::ChannelArrayBuffer<float> buffer{reader->getProperties().numChannels,
                                                   (unsigned int)numframes};
    reader->readFrames(0, buffer.getView());
    ov.push(buffer.getView());
    ov.finalize();
    float gainscaler = ov.globalpeak > 0.0f ? 0.99 / ov.globalpeak : 1.0f;
    fmt::println("{} analysis items, max peak {}dB", ov.analysis_items.size(),
                 xenakios::gainToDecibels(ov.globalpeak));
    // Gray16Image img;
    int peakh = 768;
    // cimg_library::CImg<unsigned short> img(ov.analysis_items.size(), peakh, 1, 1, 0);
    // img.resize(ov.analysis_items.size(), peakh);
    cimg_library::CImg<unsigned short> img(ov.analysis_items.size(), peakh, 1, 3, 0);
    for (int x = 0; x < ov.analysis_items.size(); ++x)
    {
        const auto &item = ov.analysis_items[x];
        const float *pct = item.percentages;

        // If it fits in int (it should — it's a pixel count), skip the float math entirely.
        // Clamp to peakh so we don't draw out of bounds; keeps set_pixel_safe cheap.
        int sumlevel = static_cast<int>(peakh * item.gain * gainscaler);
        if (sumlevel <= 0)
            continue;
        sumlevel = std::min(sumlevel, peakh); // <<< don't draw past the top

        // Cumulative normalized boundaries (spans)
        const float span0 = pct[0];
        const float span1 = pct[0] + pct[1];

        // Convert to integer pixel boundaries.
        //   y < span0*sumlevel       -> segment 0 (dark)
        //   span0*sumlevel <= y < span1*sumlevel -> segment 1 (mid)
        //   y >= span1*sumlevel      -> segment 2 (bright)
        // ceil() gives the smallest integer y that lands in the *next* segment,
        // matching the original "< span" / ">= span" inequalities.
        int b0 = static_cast<int>(std::ceil(span0 * sumlevel));
        int b1 = static_cast<int>(std::ceil(span1 * sumlevel));
        b0 = std::clamp(b0, 0, sumlevel);
        b1 = std::clamp(b1, b0, sumlevel);
        auto color = make_gray(0.1);
        img.draw_line(x, peakh, x, peakh - b0, color.data());
        color = make_gray(0.5);
        img.draw_line(x, peakh - b0, x, peakh - b1, color.data());
        color = make_gray(1.0);
        img.draw_line(x, peakh - b1, x, peakh - sumlevel, color.data());
    }
    img.save(R"(C:\MusicAudio\sourcesamples\test_signals\sweeps_blick\audio_overview.png)");
}

int main(int argc, char **argv)
{
    try
    {
        std::array<float, 3> cutoffs{250.0f, 1000.0f, 5000.0f};
        if (argc == 2)
            testmultiwave(argv[1], cutoffs);
        else if (argc == 5)
            testmultiwave(argv[1], {std::stof(argv[2]), std::stof(argv[3]), std::stof(argv[4])});
        else
            throw std::runtime_error("invalid number of arguments");
    }
    catch (std::exception &ex)
    {
        fmt::println("{}", ex.what());
        return 1;
    }
    return 0;
}