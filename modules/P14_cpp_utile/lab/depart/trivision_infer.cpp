// TriVision in C++: camera frames -> YOUR preprocessing (P14.6) -> ONNX Runtime -> classes.
// (P14 lab, steps G and H; the Python twin is infer.py.)
//
//   ./build/trivision_infer --model models/teacher.onnx --threads 1
//
// Reads data/frames.txt (count, height, width, then one label per frame) and data/frames.u8
// (the frames, height x width x 3 bytes each, one after the other), one frame at a time like
// a camera stream; shrinks each frame by 4 with trivision::box_downscale; runs the model on
// it; writes the logits to a CSV file and prints the accuracy and the latencies.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "preprocess.hpp"

namespace {  // an unnamed namespace: these helpers are visible in this file only

using Clock = std::chrono::steady_clock;  // a monotonic clock, for durations

double ms_between(Clock::time_point start, Clock::time_point stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

/// Nearest-rank percentile of ``values`` (0 < q <= 100), the same definition as infer.py.
double percentile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  const auto rank = static_cast<std::size_t>(q / 100.0 * static_cast<double>(values.size()) +
                                             0.999999);  // ceil, without floating noise
  return values[std::max<std::size_t>(rank, 1) - 1];
}

struct Options {
  std::string model;
  std::string frames = "data/frames";
  std::string out = "results/predictions_cpp.csv";
  int threads = 1;
  int factor = 4;
};

// argc: the number of words on the command line; argv: those words (argv[0] is the program).
Options parse(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (i + 1 >= argc) throw std::invalid_argument("missing value after " + arg);
    const std::string value = argv[++i];
    if (arg == "--model") options.model = value;
    else if (arg == "--frames") options.frames = value;
    else if (arg == "--out") options.out = value;
    else if (arg == "--threads") options.threads = std::stoi(value);
    else if (arg == "--factor") options.factor = std::stoi(value);
    else throw std::invalid_argument("unknown option " + arg);
  }
  if (options.model.empty()) throw std::invalid_argument("--model is required");
  return options;
}

}  // namespace

// "int main(...) try { ... } catch ...": the whole body of main is one try block, so any
// exception ends here with a message and the exit code 1 (see the catch clauses at the end).
int main(int argc, char** argv) try {
  const auto started = Clock::now();
  const Options options = parse(argc, argv);

  // --- the frames: a text file for the sizes and labels, a binary file for the pixels
  std::ifstream meta(options.frames + ".txt");
  if (!meta) throw std::runtime_error("cannot open " + options.frames + ".txt");
  int count = 0, height = 0, width = 0;
  meta >> count >> height >> width;  // >> reads the next number of the text file
  std::vector<int> labels(static_cast<std::size_t>(count));
  for (int& label : labels) meta >> label;
  std::ifstream pixels(options.frames + ".u8", std::ios::binary);
  if (!pixels) throw std::runtime_error("cannot open " + options.frames + ".u8");
  const std::size_t frame_bytes = static_cast<std::size_t>(height) * width * 3;
  std::vector<std::uint8_t> frame(frame_bytes);  // reused for every frame

  // --- ONNX Runtime: an environment, session options, a session (the loaded model)
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "trivision");
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(options.threads);
  session_options.SetInterOpNumThreads(1);
  session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  Ort::Session session(env, options.model.c_str(), session_options);
  Ort::AllocatorWithDefaultOptions allocator;
  const Ort::AllocatedStringPtr input_name = session.GetInputNameAllocated(0, allocator);
  const Ort::AllocatedStringPtr output_name = session.GetOutputNameAllocated(0, allocator);
  const char* input_names[] = {input_name.get()};
  const char* output_names[] = {output_name.get()};
  const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const int out_h = height / options.factor, out_w = width / options.factor;
  const std::array<std::int64_t, 4> shape = {1, 3, out_h, out_w};
  const double ready_s = ms_between(started, Clock::now()) / 1000.0;

  // One prediction: preprocess, then run the model on a tensor that USES the vector's memory
  // (CreateTensor copies nothing: the vector must stay alive until Run returns).
  auto predict = [&](std::vector<std::uint8_t>& chw) {
    Ort::Value input = Ort::Value::CreateTensor<std::uint8_t>(memory, chw.data(), chw.size(),
                                                              shape.data(), shape.size());
    return session.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
  };

  // read() wants a char*: reinterpret_cast views the bytes of the vector as chars (no copy).
  pixels.read(reinterpret_cast<char*>(frame.data()), static_cast<std::streamsize>(frame_bytes));
  std::vector<std::uint8_t> warm = trivision::box_downscale(frame, height, width, options.factor);
  predict(warm);  // warm-up: the first run allocates memory and picks the kernels
  pixels.seekg(0);

  std::vector<double> prep_ms, infer_ms, total_ms;
  std::vector<std::array<float, 6>> all_logits;
  int correct = 0;
  for (int i = 0; i < count; ++i) {
    pixels.read(reinterpret_cast<char*>(frame.data()), static_cast<std::streamsize>(frame_bytes));
    const auto t0 = Clock::now();
    std::vector<std::uint8_t> chw = trivision::box_downscale(frame, height, width, options.factor);
    const auto t1 = Clock::now();
    std::vector<Ort::Value> outputs = predict(chw);
    const float* logits = outputs[0].GetTensorData<float>();
    const auto best = static_cast<int>(std::max_element(logits, logits + 6) - logits);
    const auto t2 = Clock::now();
    prep_ms.push_back(ms_between(t0, t1));
    infer_ms.push_back(ms_between(t1, t2));
    total_ms.push_back(ms_between(t0, t2));
    correct += best == labels[static_cast<std::size_t>(i)];
    std::array<float, 6> row{};
    std::copy(logits, logits + 6, row.begin());
    all_logits.push_back(row);
  }

  std::filesystem::create_directories(std::filesystem::path(options.out).parent_path());
  std::ofstream csv(options.out);
  csv << "index,label,predicted,logit0,logit1,logit2,logit3,logit4,logit5\n";
  for (int i = 0; i < count; ++i) {
    const auto& row = all_logits[static_cast<std::size_t>(i)];
    csv << i << ',' << labels[static_cast<std::size_t>(i)] << ','
        << std::max_element(row.begin(), row.end()) - row.begin();
    for (float value : row) csv << ',' << std::format("{:.9g}", value);
    csv << '\n';
  }

  // std::format (C++20) fills each {} with the next argument, like an f-string in Python.
  std::cout << std::format("model {}, {} thread(s), {} frames {}x{} -> {}x{} (box, C++)\n",
                           options.model, options.threads, count, width, height, out_w, out_h);
  std::cout << std::format("ready after {:.3f} s (model loaded)\n", ready_s);
  std::cout << std::format("accuracy {:.3f} ({}/{})\n", static_cast<double>(correct) / count,
                           correct, count);
  // Each element is a pair (name, address of a vector); [name, values] unpacks it, as in
  // "for name, values in ..." in Python.
  for (const auto& [name, values] : {std::pair{"preprocess", &prep_ms},
                                     std::pair{"inference ", &infer_ms},
                                     std::pair{"total     ", &total_ms}}) {
    std::cout << std::format("{}  p50 {:.3f} ms  p95 {:.3f} ms\n", name, percentile(*values, 50),
                             percentile(*values, 95));
  }
  std::cout << "predictions: " << options.out << "\n";
  return 0;
} catch (const Ort::Exception& error) {  // an error reported by ONNX Runtime
  std::cerr << "ONNX Runtime error: " << error.what() << "\n";
  return 1;
} catch (const std::exception& error) {  // our own errors (options, files, preprocessing)
  std::cerr << "error: " << error.what() << "\n";
  return 1;
}
