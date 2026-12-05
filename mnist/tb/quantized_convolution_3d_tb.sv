// ================================================================
//
// Date  : Dec 5, 2026
// Author: Ishaan Parikh
//
// Testbench for the 3x3xK quantized convolution using a reference
// model with directed and random vectors. K = 8 matches layer 3.
//
// ================================================================

`ifndef _QUANTIZED_CONVOLUTION_3D_TB_SV_
`define _QUANTIZED_CONVOLUTION_3D_TB_SV_

`include "rtl/quant_params.sv"

module quantized_convolution_3d_tb;

    localparam int K = 8;
    localparam int NUM_RANDOM = 1000;

    logic signed [ACTIVATION_BITS-1:0] pixels  [0:K-1][0:8];
    logic signed [    WEIGHT_BITS-1:0] weights [0:K-1][0:8];
    logic signed [      BIAS_BITS-1:0] full_bias;
    logic        [   SCALE_M_BITS-1:0] quant_scale_mult;
    logic signed [ACTIVATION_BITS-1:0] quant_offset;
    logic signed [ACTIVATION_BITS-1:0] out_relu, out_no_relu;

    quantized_convolution_3d #(
        .RELU_ON (1),
        .K       (K)
    ) dut_relu (
        .pixels          (pixels),
        .weights         (weights),
        .full_bias       (full_bias),
        .quant_scale_mult(quant_scale_mult),
        .quant_offset    (quant_offset),
        .quantized_value (out_relu)
    );

    quantized_convolution_3d #(
        .RELU_ON (0),
        .K       (K)
    ) dut_no_relu (
        .pixels          (pixels),
        .weights         (weights),
        .full_bias       (full_bias),
        .quant_scale_mult(quant_scale_mult),
        .quant_offset    (quant_offset),
        .quantized_value (out_no_relu)
    );

    integer num_tests, num_errors;

    //Reference model: sum over channels, add bias, then requantize
    function automatic int expected_value(input bit relu);
        longint x, product, rounded, scaled;
        x = full_bias;
        for (int k = 0; k < K; k++) begin
            for (int i = 0; i < 9; i++) begin
                x = x + pixels[k][i] * weights[k][i];
            end
        end
        if (relu && x < 0) begin
            x = 0;
        end
        product = longint'(quant_scale_mult) * x;
        rounded = (product >>> SCALE_SHIFT) + ((product >>> (SCALE_SHIFT - 1)) & 1);
        scaled  = rounded + quant_offset;
        if (scaled > 127)  return 127;
        if (scaled < -128) return -128;
        return int'(scaled);
    endfunction

    task automatic check(input string name);
        int want_relu, want_no_relu;
        #1;
        want_relu    = expected_value(1);
        want_no_relu = expected_value(0);
        num_tests = num_tests + 1;
        if (out_relu !== want_relu || out_no_relu !== want_no_relu) begin
            num_errors = num_errors + 1;
            if (num_errors <= 20)
                $display("MISS %s | relu got %0d want %0d | no relu got %0d want %0d",
                         name, out_relu, want_relu, out_no_relu, want_no_relu);
        end
    endtask

    task automatic fill(input int pixel_value, input int weight_value);
        for (int k = 0; k < K; k++) begin
            for (int i = 0; i < 9; i++) begin
                pixels[k][i]  = ACTIVATION_BITS'(pixel_value);
                weights[k][i] = WEIGHT_BITS'(weight_value);
            end
        end
    endtask

    initial begin
        num_tests  = 0;
        num_errors = 0;

        // directed, scale of 1.0 (65536) unless noted
        full_bias = 0; quant_scale_mult = 65536; quant_offset = 0;
        fill(0, 0);   check("all zeros");
        fill(1, 1);   check("all ones");           // 72
        fill(-1, 1);  check("negative sum");       // -72, ReLU gives 0
        full_bias = -72;
        fill(1, 1);   check("bias cancels sum");
        full_bias = 1000000;
        fill(0, 0);   check("bias only, saturates");
        full_bias = 0; quant_scale_mult = 1;
        fill(-128, -128); check("max positive sum");  // 72 * 16384
        fill(-128, 127);  check("max negative sum");  // 72 * -16256

        // One channel and tap at a time, scale 1.0
        quant_scale_mult = 65536;
        for (int k = 0; k < K; k++) begin
            for (int i = 0; i < 9; i++) begin
                fill(0, 0);
                pixels[k][i]  = 3;
                weights[k][i] = 10;
                check($sformatf("only channel %0d tap %0d", k, i));  // 30
            end
        end

        // Random vectors with scales near the real model so few saturate
        for (int t = 0; t < NUM_RANDOM; t++) begin
            for (int k = 0; k < K; k++) begin
                for (int i = 0; i < 9; i++) begin
                    pixels[k][i]  = $urandom();
                    weights[k][i] = $urandom();
                end
            end
            full_bias        = $signed(21'($urandom()));
            quant_scale_mult = $urandom_range(0, 1 << 7);
            quant_offset     = $urandom();
            check($sformatf("random %0d", t));
        end

        if (num_errors == 0) begin
            $display("QUANTIZED CONVOLUTION 3D TB: PASS -- %0d tests, 0 errors", num_tests);
            $finish;
        end else begin
            $fatal(1, "QUANTIZED CONVOLUTION 3D TB: FAIL -- %0d tests, %0d errors",
                   num_tests, num_errors);
        end
    end

endmodule

`endif  // _QUANTIZED_CONVOLUTION_3D_TB_SV_
