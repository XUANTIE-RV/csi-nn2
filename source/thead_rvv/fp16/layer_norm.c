/*
 * Copyright (C) 2016-2023 C-SKY Microsystems Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "rvv/rvv.h"

/*************************************************************
    note: support flexible vlen
*************************************************************/
int shl_rvv_layer_norm_fp16(struct csinn_tensor *input, struct csinn_tensor *output,
                            struct csinn_tensor *gamma, struct csinn_tensor *beta,
                            struct csinn_layer_norm_params *params)
{
    /* TODO: fp16 quantize */
    if (fabs(input->qinfo->scale - 1) > FLT_EPSILON ||
        fabs(gamma->qinfo->scale - 1) > FLT_EPSILON ||
        fabs(output->qinfo->scale - 1) > FLT_EPSILON) {
        shl_debug_error("unsupport fp16 quantization of layer_norm op\n");
        return CSINN_FALSE;
    }

    if (params->center == false || params->scale == false) {
        shl_debug_error("Layer norm only support center & scale == true\n");
        return CSINN_FALSE;
    }
    if (input->layout == CSINN_LAYOUT_NC1HWC0) {
        shl_rvv_tensor_nc1xc0_to_ndarray_replace_fp16(input);
    }
    __fp16 *input_data = (__fp16 *)input->data;
    __fp16 *output_data = (__fp16 *)output->data;
    __fp16 *gamma_data = (__fp16 *)gamma->data;
    __fp16 *beta_data = (__fp16 *)beta->data;

    /* support negative axis */
    int axis = params->axis >= 0 ? params->axis : (params->axis + input->dim_count);

    int32_t batches = 1;
    for (int i = 0; i < axis; i++) {
        batches *= input->dim[i];
    }
    int32_t norm_size = 1;
    for (int i = axis; i < input->dim_count; i++) {
        norm_size *= input->dim[i];
    }

    float *tmp = (float *)shl_mem_alloc(norm_size * sizeof(float));
    for (int b = 0; b < batches; b++) {
        __fp16 *input_ptr = input_data + b * norm_size;
        __fp16 *output_ptr = output_data + b * norm_size;

        vfloat32m1_t _sum1 = vfmv_v_f_f32m1(0.0f, 1);
        __fp16 *in0 = input_ptr;
        int size = norm_size;
        while (size > 0) {
            int vl = vsetvl_e16m1(size);
            vfloat16m1_t _in = vle16_v_f16m1(in0, vl);
            in0 += vl;
            vfloat32m2_t _in_f32 = vfwcvt_f_f_v_f32m2(_in, vl);
            _sum1 = vfredusum_vs_f32m2_f32m1(vundefined_f32m1(), _in_f32, _sum1, vl);
            size -= vl;
        }
        float sum1 = vfmv_f_s_f32m1_f32(_sum1);
        float mean = sum1 / norm_size;

        vfloat32m1_t _sum2 = vfmv_v_f_f32m1(0.0f, 1);
        float *t0 = tmp;
        in0 = input_ptr;
        size = norm_size;
        while (size > 0) {
            int vl = vsetvl_e16m1(size);
            vfloat16m1_t _in = vle16_v_f16m1(in0, vl);
            in0 += vl;
            vfloat32m2_t _in_f32 = vfwcvt_f_f_v_f32m2(_in, vl);
            vfloat32m2_t _tmp = vfsub_vf_f32m2(_in_f32, mean, vl);
            vse32_v_f32m2(t0, _tmp, vl);
            t0 += vl;
            vfloat32m2_t _mul_w = vfmul_vv_f32m2(_tmp, _tmp, vl);
            _sum2 = vfredusum_vs_f32m2_f32m1(vundefined_f32m1(), _mul_w, _sum2, vl);
            size -= vl;
        }
        float var = vfmv_f_s_f32m1_f32(_sum2) / norm_size;
        float std = sqrt(var + params->epsilon);

        __fp16 *g0 = gamma_data;
        __fp16 *b0 = beta_data;
        t0 = tmp;
        size = norm_size;
        while (size > 0) {
            int vl = vsetvl_e16m1(size);
            vfloat32m2_t _tmp = vle32_v_f32m2(t0, vl);
            t0 += vl;
            vfloat32m2_t _gamma = vfwcvt_f_f_v_f32m2(vle16_v_f16m1(g0, vl), vl);
            g0 += vl;
            vfloat32m2_t _beta = vfwcvt_f_f_v_f32m2(vle16_v_f16m1(b0, vl), vl);
            b0 += vl;
            vfloat32m2_t _tmp2 = vfdiv_vf_f32m2(_tmp, std, vl);
            vfloat32m2_t _res = vfmacc_vv_f32m2(_beta, _tmp2, _gamma, vl);
            vse16_v_f16m1(output_ptr, vfncvt_f_f_w_f16m1(_res, vl), vl);
            output_ptr += vl;
            size -= vl;
        }
    }
    shl_mem_free(tmp);

    return CSINN_TRUE;
}
