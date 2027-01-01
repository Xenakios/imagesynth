#include <iostream>

#include "imgui.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"
#include <GLFW/glfw3.h>
#include "audio/choc_AudioFileFormat_WAV.h"
#include "multibandthumb.h"
#include "containers/choc_Value.h"
#include "text/choc_Files.h"
#include "xap_utils.h"

inline void draw_thumb(MultiBandAudioThumbNail &ov, const ImVec4 &locolor, const ImVec4 &midcolor,
                       const ImVec4 &hicolor, ImDrawList *draw, const ImVec2 &pos, int peakw,
                       int peakh, float gainscaler)
{
    for (int x = 0; x < peakw; ++x)
    {
        int i = std::round((double)ov.analysis_items_count() / peakw * x);
        const auto &item = ov.get_analysis_frame(i);
        bool clipped = (item.gain * gainscaler) >= 1.0f;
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
        draw->AddLine(ImVec2(pos.x + x, pos.y + peakh), ImVec2(pos.x + x, pos.y + (peakh - b0)),
                      ImGui::ColorConvertFloat4ToU32(locolor));
        draw->AddLine(ImVec2(pos.x + x, pos.y + (peakh - b0)),
                      ImVec2(pos.x + x, pos.y + (peakh - b1)),
                      ImGui::ColorConvertFloat4ToU32(midcolor));
        draw->AddLine(ImVec2(pos.x + x, pos.y + (peakh - b1)),
                      ImVec2(pos.x + x, pos.y + (peakh - sumlevel)),
                      ImGui::ColorConvertFloat4ToU32(hicolor));
        if (clipped)
        {
            draw->AddLine(ImVec2(pos.x + x, pos.y), ImVec2(pos.x + x, pos.y + peakh),
                          IM_COL32(255, 0, 0, 255));
        }
    }
}

static std::vector<std::string> droppedFiles;

void DropCallback(GLFWwindow *window, int count, const char **paths)
{
    for (int i = 0; i < count; i++)
    {
        droppedFiles.push_back(paths[i]);
    }
}

inline choc::value::Value color_to_value(ImVec4 color)
{
    auto result = choc::value::createObject("c");
    result.setMember("r", color.x);
    result.setMember("g", color.y);
    result.setMember("b", color.z);
    result.setMember("a", color.w);
    return result;
}

inline void color_from_value(choc::value::ValueView v, ImVec4 &dest)
{
    if (!v.isObject())
        return;
    dest.x = v["r"].getWithDefault(0.0f);
    dest.y = v["g"].getWithDefault(0.0f);
    dest.z = v["b"].getWithDefault(0.0f);
    dest.w = v["a"].getWithDefault(0.0f);
}

int main()
{
    auto jsonstate = choc::file::loadFileAsString(
        R"(C:\MusicAudio\sourcesamples\test_signals\sweeps_blick\imgui.json)");
    auto restoredstate = choc::json::parse(jsonstate);

    choc::audio::WAVAudioFileFormat<false> format;
    MultiBandAudioThumbNail ov{256, 44100.0, 250, 1000, 5000};

    //  Initialize GLFW
    if (!glfwInit())
        return -1;

    // OpenGL version
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow *window = glfwCreateWindow(1800, 720, "Dear ImGui + CMake", nullptr, nullptr);

    if (!window)
    {
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glfwSetDropCallback(window, DropCallback);
    // Initialize Dear ImGui
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();

    ImGui::StyleColorsDark();

    // Initialize backends
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");
    float volume = restoredstate["volume"].getWithDefault(0.0f);
    float locut = restoredstate["locutoff"].getWithDefault(250.0f);
    float midcut = restoredstate["midcutoff"].getWithDefault(1000.0f);
    float hicut = restoredstate["hicutoff"].getWithDefault(5000.0f);
    if (restoredstate.hasObjectMember("filepath"))
    {
        droppedFiles.push_back(restoredstate["filepath"].getWithDefault(""));
    }
    ImVec4 locolor = ImVec4(1.0f, 0.0f, 0.0f, 1.0f);
    color_from_value(restoredstate["lowcolor"], locolor);
    ImVec4 midcolor = {0.0f, 1.0f, 0.0f, 1.0f};
    color_from_value(restoredstate["midcolor"], midcolor);
    ImVec4 hicolor = {0.0f, 1.0f, 1.0f, 1.0f};
    color_from_value(restoredstate["highcolor"], hicolor);

    choc::buffer::ChannelArrayBuffer<float> buffer;
    std::string currentlyloaded;
    std::string wavestate = "No audio file loaded";
    // Main loop
    while (!glfwWindowShouldClose(window))
    {
        glfwPollEvents();
        if (!droppedFiles.empty())
        {
            currentlyloaded.clear();
            auto reader = format.createReader(droppedFiles.back());
            if (reader)
            {
                auto numframes = reader->getProperties().numFrames;
                buffer = choc::buffer::ChannelArrayBuffer<float>{
                    reader->getProperties().numChannels, (unsigned int)numframes};
                reader->readFrames(0, buffer.getView());
                ov.dsamplerate_inv = 1.0 / reader->getProperties().sampleRate;
                ov.reset(locut, midcut, hicut);
                ov.push(buffer.getView());
                ov.finalize();
                currentlyloaded = droppedFiles.back();
                wavestate = "";
            }
            else
                wavestate = "Could not load file " + droppedFiles.back();
            droppedFiles.clear();
        }
        // Start new frame
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // Your GUI
        ImGui::Begin("Multiband Wave");
        float gain = xenakios::decibelsToGain(volume);
        float slidw = 200.0f;
        ImGui::SetNextItemWidth(slidw);
        // ImGui::DragFloat("Volume", &volume, 1.0, -24.0f, 24.0f);
        ImGui::SliderFloat("Volume", &volume, -24.0f, 24.0f);
        ImGui::SameLine();
        bool filterchanged = false;
        ImGui::SetNextItemWidth(slidw);
        ImGui::SliderFloat("Low cutoff", &locut, 50.0f, 1000.0f, "%.0f Hz",
                           ImGuiSliderFlags_Logarithmic);
        ImGui::SameLine();
        filterchanged |= ImGui::IsItemDeactivatedAfterEdit();
        ImGui::SetNextItemWidth(slidw);
        ImGui::SliderFloat("Mid cutoff", &midcut, 200.0f, 2000.0f, "%.0f Hz",
                           ImGuiSliderFlags_Logarithmic);
        ImGui::SameLine();
        filterchanged |= ImGui::IsItemDeactivatedAfterEdit();
        ImGui::SetNextItemWidth(slidw);
        ImGui::SliderFloat("High cutoff", &hicut, 2000.0f, 10000.0f, "%.0f Hz",
                           ImGuiSliderFlags_Logarithmic);
        filterchanged |= ImGui::IsItemDeactivatedAfterEdit();
        if (filterchanged)
        {
            ov.reset(locut, midcut, hicut);
            ov.push(buffer.getView());
            ov.finalize();
            // std::cout << locut << " " << midcut << " " << hicut << std::endl;
        }

        ImGui::ColorEdit4("Waveform bass color", (float *)&locolor, ImGuiColorEditFlags_NoInputs);
        ImGui::SameLine();
        ImGui::ColorEdit4("Waveform mids color", (float *)&midcolor, ImGuiColorEditFlags_NoInputs);
        ImGui::SameLine();
        ImGui::ColorEdit4("Waveform treble color", (float *)&hicolor, ImGuiColorEditFlags_NoInputs);

        // if (ImGui::Button("Click me"))
        //     std::cout << "Button clicked!\n";
        ImDrawList *draw = ImGui::GetWindowDrawList();
        ImVec2 pos = ImGui::GetCursorScreenPos();
        if (wavestate.empty() && ov.analysis_items_count())
        {
            int peakh = 400;
            float gainscaler = (1.0 / ov.globalpeak) * gain;
            draw_thumb(ov, locolor, midcolor, hicolor, draw, pos,
                       ImGui::GetContentRegionAvail().x - 1, peakh, gainscaler);
            ImGui::Dummy(ImVec2(ov.analysis_items_count(), peakh));
        }
        else
            ImGui::Text(wavestate.c_str());

        ImGui::End();

        // Render
        ImGui::Render();

        int display_w, display_h;
        glfwGetFramebufferSize(window, &display_w, &display_h);

        glViewport(0, 0, display_w, display_h);
        glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }
    auto state = choc::value::createObject("state");
    state.setMember("volume", volume);
    state.setMember("locutoff", locut);
    state.setMember("midcutoff", midcut);
    state.setMember("hicutoff", hicut);
    state.setMember("lowcolor", color_to_value(locolor));
    state.setMember("midcolor", color_to_value(midcolor));
    state.setMember("highcolor", color_to_value(hicolor));
    if (!currentlyloaded.empty())
        state.setMember("filepath", currentlyloaded);
    auto jsontxt = choc::json::toString(state, true);
    choc::file::replaceFileWithContent(
        R"(C:\MusicAudio\sourcesamples\test_signals\sweeps_blick\imgui.json)", jsontxt);
    // Cleanup
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}
