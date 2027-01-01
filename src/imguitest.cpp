#include <iostream>

#include "imgui.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"
#include <GLFW/glfw3.h>
#include "audio/choc_AudioFileFormat_WAV.h"
#include "multibandthumb.h"
#include "containers/choc_Value.h"
#include "text/choc_Files.h"

int main()
{
    auto jsonstate = choc::file::loadFileAsString(
        R"(C:\MusicAudio\sourcesamples\test_signals\sweeps_blick\imgui.json)");
    auto restoredstate = choc::json::parse(jsonstate);
    std::string wavpath = R"(E:\MusicAudio\sourcesamples\count.wav)";
    choc::audio::WAVAudioFileFormat<false> format;
    auto reader = format.createReader(wavpath);
    if (!reader)
        throw std::runtime_error("could not open audio file");
    MultiBandAudioThumbNail ov{256, reader->getProperties().sampleRate, 250, 1000, 5000};
    auto numframes = reader->getProperties().numFrames;
    choc::buffer::ChannelArrayBuffer<float> buffer{reader->getProperties().numChannels,
                                                   (unsigned int)numframes};
    reader->readFrames(0, buffer.getView());
    ov.push(buffer.getView());
    ov.finalize();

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

    // Initialize Dear ImGui
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();

    ImGui::StyleColorsDark();

    // Initialize backends
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");
    float gain = restoredstate["gain"].getWithDefault(1.0f);
    float hicut = restoredstate["hicutoff"].getWithDefault(5000.0f);
    // Main loop
    while (!glfwWindowShouldClose(window))
    {
        glfwPollEvents();

        // Start new frame
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // Your GUI
        ImGui::Begin("Multiband Wave");

        ImGui::SliderFloat("Gain", &gain, 0.0f, 1.0f);
        ImGui::SliderFloat("High cutoff", &hicut, 2000.0f, 10000.0f, "%.0f Hz",
                           ImGuiSliderFlags_Logarithmic);
        if (ImGui::IsItemDeactivatedAfterEdit())
        {
            std::cout << "should recalculate thumb with hicut frequencu " << hicut << std::endl;
        }

        static float midcolor[4] = {0.2f, 0.6f, 0.9f, 1.0f};
        static float hicolor[4] = {0.2f, 0.6f, 0.9f, 1.0f};
        static ImVec4 locolor = ImVec4(0.2f, 0.6f, 0.9f, 1.0f);

        ImGui::ColorEdit4("Waveform bass color", (float *)&locolor);

        ImGui::ColorEdit4("Waveform mids color", midcolor);
        ImGui::ColorEdit4("Waveform treble color", hicolor);
        // if (ImGui::Button("Click me"))
        //     std::cout << "Button clicked!\n";
        //  ImGui::Begin("Custom Drawing");

        ImDrawList *draw = ImGui::GetWindowDrawList();
        ImVec2 pos = ImGui::GetCursorScreenPos();
        int peakh = 400;
        float gainscaler = 1.0 / ov.globalpeak * gain;
        for (int x = 0; x < ov.analysis_items_count(); ++x)
        {
            const auto &item = ov.get_analysis_frame(x);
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
            // auto color = make_gray(0.1);
            draw->AddLine(ImVec2(pos.x + x, pos.y + peakh), ImVec2(pos.x + x, pos.y + (peakh - b0)),
                          ImGui::ColorConvertFloat4ToU32(locolor), 1.0f);
            draw->AddLine(ImVec2(pos.x + x, pos.y + (peakh - b0)),
                          ImVec2(pos.x + x, pos.y + (peakh - b1)), IM_COL32(0, 255, 0, 255), 1.0f);
            draw->AddLine(ImVec2(pos.x + x, pos.y + (peakh - b1)),
                          ImVec2(pos.x + x, pos.y + (peakh - sumlevel)), IM_COL32(0, 255, 255, 255),
                          1.0f);
            // img.draw_line(x, peakh, x, peakh - b0, color.data());
            // color = make_gray(0.5);
            // img.draw_line(x, peakh - b0, x, peakh - b1, color.data());
            // color = make_gray(1.0);
            // img.draw_line(x, peakh - b1, x, peakh - sumlevel, color.data());
        }
        // Line

        ImGui::Dummy(ImVec2(ov.analysis_items_count(), peakh));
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
    state.setMember("gain", gain);
    state.setMember("hicutoff", hicut);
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
