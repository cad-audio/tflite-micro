/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow/lite/micro/kernels/fully_connected.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/fully_connected.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/xtensa/xtensa.h"
#include "tensorflow/lite/micro/kernels/xtensa/xtensa_fully_connected.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {

namespace {

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {

  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const TfLiteEvalTensor* filter =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const TfLiteEvalTensor* bias =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  TFLITE_DCHECK(node->user_data != nullptr);

  const auto& data =
      *(static_cast<const OpDataFullyConnected*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  switch (input->type) {
    case kTfLiteFloat32: {
      return XtensaEvalFullyConnectedQuantizedFloat32(
        context, node, data, input, filter, bias, output);
    }

    case kTfLiteInt8: {
      switch (filter->type) {
        case kTfLiteInt8: {
          switch (output->type) {
            case kTfLiteInt8: {
              return XtensaEvalFullyConnectedQuantizedInt8(
                  context, node, data, input, filter, bias, output);
              break;
            }
            case kTfLiteInt16: {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
              if (!data.is_per_channel) {
                const RuntimeShape& output_shape =
                    tflite::micro::GetTensorShape(output);
                const int num_batches = FlatSizeSkipDim(
                    output_shape, output_shape.DimensionsCount() - 1);
                const int output_depth =
                    output_shape.Dims(output_shape.DimensionsCount() - 1);
                const RuntimeShape& filter_shape =
                    tflite::micro::GetTensorShape(filter);
                const int filter_dim_count = filter_shape.DimensionsCount();
                const int accum_depth =
                    filter_shape.Dims(filter_dim_count - 1);
                FullyConnectedParams op_params =
                    FullyConnectedParamsQuantized(data);
                if (num_batches == 1) {
                  TF_LITE_ENSURE_EQ(
                      context,
                      xa_nn_matXvec_out_stride_sym8sxasym8s_16(
                          tflite::micro::GetTensorData<int16_t>(output),
                          tflite::micro::GetTensorData<int8_t>(filter),
                          tflite::micro::GetTensorData<int8_t>(input),
                          tflite::micro::GetOptionalTensorData<int32_t>(bias),
                          output_depth, accum_depth, accum_depth, 1,
                          op_params.input_offset, op_params.output_multiplier,
                          op_params.output_shift),
                      0);
                } else {
                  TF_LITE_ENSURE_EQ(
                      context,
                      xa_nn_matmul_sym8sxasym8s_sym16s(
                          tflite::micro::GetTensorData<int16_t>(output),
                          tflite::micro::GetTensorData<int8_t>(filter),
                          tflite::micro::GetTensorData<int8_t>(input),
                          tflite::micro::GetOptionalTensorData<int32_t>(bias),
                          output_depth, accum_depth, accum_depth, num_batches,
                          accum_depth, output_depth, 1, op_params.input_offset,
                          op_params.output_multiplier, op_params.output_shift),
                      0);
                }
                return kTfLiteOk;
              }
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
              tflite::reference_integer_ops::FullyConnected(
                  FullyConnectedParamsQuantized(data),
                  tflite::micro::GetTensorShape(input),
                  tflite::micro::GetTensorData<int8_t>(input),
                  tflite::micro::GetTensorShape(filter),
                  tflite::micro::GetTensorData<int8_t>(filter),
                  tflite::micro::GetTensorShape(bias),
                  tflite::micro::GetOptionalTensorData<int32_t>(bias),
                  tflite::micro::GetTensorShape(output),
                  tflite::micro::GetTensorData<int16_t>(output));
              return kTfLiteOk;
            }
            default: {
              MicroPrintf("Output type %s (%d) not supported.",
                        TfLiteTypeGetName(output->type), input->type);
              return kTfLiteError;
            }
          }
        }
        case kTfLiteInt4: {
          return XtensaEvalFullyConnectedQuantizedInt8(
              context, node, data, input, filter, bias, output);
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      TfLiteTypeGetName(filter->type), input->type);
          return kTfLiteError;
        }
      }
      break;
    }

    case kTfLiteInt16: {
      switch (filter->type) {
        case kTfLiteInt8: {
          return XtensaEvalFullyConnectedQuantizedInt16(
              context, node, data, input, filter, bias, output);
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      TfLiteTypeGetName(filter->type), input->type);
          return kTfLiteError;
        }
      }
      break;
    }

    default: {
      MicroPrintf("Input type %s (%d) not supported.",
                  TfLiteTypeGetName(input->type), input->type);
      return kTfLiteError;
    }
  }
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_FULLY_CONNECTED() {
  return tflite::micro::RegisterOp(XtensaInitFullyConnected,
                                   XtensaPrepareFullyConnected, Eval);
}

TFLMInferenceRegistration RegisterInference_FULLY_CONNECTED() {
  return tflite::micro::RegisterOp(Eval);
}

}  // namespace tflite
