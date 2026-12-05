// Example of P14 §7: the TriVision model of P11 in C++, on a grey image.
//   ORT=~/opt/onnxruntime-1.32.0
//   g++ -std=c++20 -O2 -I$ORT/include s6_ort.cpp -L$ORT/lib -lonnxruntime -Wl,-rpath,$ORT/lib -o s6
//   ./s6 ../models/teacher.onnx
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

#include <onnxruntime_cxx_api.h>

int main(int argc, char** argv) {
  const char* model = argc > 1 ? argv[1] : "teacher.onnx";  // the model's path, or teacher.onnx
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "demo");
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  Ort::Session session(env, model, options);  // loads and optimizes the model

  Ort::AllocatorWithDefaultOptions allocator;
  auto input_name = session.GetInputNameAllocated(0, allocator);
  auto output_name = session.GetOutputNameAllocated(0, allocator);
  auto shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  std::cout << "input " << input_name.get() << " [";
  for (auto d : shape) std::cout << ' ' << d;  // -1: a dimension chosen at run time
  std::cout << " ], output " << output_name.get() << "\n";

  std::vector<std::uint8_t> image(3 * 96 * 128, 128);  // a grey image, C order (3, 96, 128)
  std::array<std::int64_t, 4> dims = {1, 3, 96, 128};
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input = Ort::Value::CreateTensor<std::uint8_t>(memory, image.data(), image.size(),
                                                            dims.data(), dims.size());
  const char* inputs[] = {input_name.get()};
  const char* outputs[] = {output_name.get()};
  auto results = session.Run(Ort::RunOptions{nullptr}, inputs, &input, 1, outputs, 1);
  const float* logits = results[0].GetTensorData<float>();
  std::cout << "logits:";
  for (int k = 0; k < 6; ++k) std::cout << ' ' << logits[k];
  std::cout << "\n";
  return 0;
}
