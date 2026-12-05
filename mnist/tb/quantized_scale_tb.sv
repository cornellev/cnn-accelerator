// ================================================================
//
// Date  : Dec 5, 2026
// Author: Ishaan Parikh
//
// Testbench for the requantization unit using a reference model with
// directed and random vectors. Checks ReLU on and off.
//
// ================================================================

`ifndef _QUANTIZED_SCALE_TB_SV_
`define _QUANTIZED_SCALE_TB_SV_

`include "rtl/quant_params.sv"

module quantized_scale_tb;

    // Same width quantized_convolution uses
    localparam int INPUT_BITS = BIAS_BITS + 1;
    localparam int NUM_RANDOM = 2000;

    logic signed [     INPUT_BITS-1:0] convolution;
    logic        [   SCALE_M_BITS-1:0] quant_scale_mult;
    logic signed [ACTIVATION_BITS-1:0] quant_offset;
    logic signed [ACTIVATION_BITS-1:0] out_relu, out_no_relu;

    quantized_scale #(
        .INPUT_BITS (INPUT_BITS),
        .RELU_ON    (1)
    ) dut_relu (
        .convolution          (convolution),
        .quant_scale_mult     (quant_scale_mult),
        .quant_offset         (quant_offset),
        .quantized_convolution(out_relu)
    );

    quantized_scale #(
        .INPUT_BITS (INPUT_BITS),
        .RELU_ON    (0)
    ) dut_no_relu (
        .convolution          (convolution),
        .quant_scale_mult     (quant_scale_mult),
        .quant_offset         (quant_offset),
        .quantized_convolution(out_no_relu)
    );

    integer num_tests, num_errors;

    //Reference model: ReLU, multiply, round half up, add offset, saturate
    function automatic int expected_value(input bit relu);
        longint x, product, rounded, scaled;
        x = convolution;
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

    task automatic set(input longint x, input longint m, input int offset);
        convolution      = INPUT_BITS'(x);
        quant_scale_mult = SCALE_M_BITS'(m);
        quant_offset     = ACTIVATION_BITS'(offset);
    endtask

    task automatic check(input string name);
        int want_relu, want_no_relu;
        #1;
        want_relu    = expected_value(1);
        want_no_relu = expected_value(0);
        num_tests = num_tests + 1;
        if (out_relu !== want_relu || out_no_relu !== want_no_relu) begin
            num_errors = num_errors + 1;
            if (num_errors <= 20)
                $display("MISS %s | x=%0d m=%0d off=%0d | relu got %0d want %0d | no relu got %0d want %0d",
                         name, convolution, quant_scale_mult, quant_offset,
                         out_relu, want_relu, out_no_relu, want_no_relu);
        end
    endtask

    initial begin
        num_tests  = 0;
        num_errors = 0;

        // directed (65536 is a scale of 1.0, 32768 is 0.5)
        set(0, 12345, 0);        check("zero input");
        set(0, 12345, -7);       check("zero input with offset");
        set(-100, 65536, 0);     check("negative input");
        set(50, 65536, 0);       check("scale of one");
        set(50, 65536, -128);    check("scale of one, min offset");
        set(1, 32768, 0);        check("tie rounds up");          // 0.5 -> 1
        set(-1, 32768, 0);       check("negative tie rounds up"); // -0.5 -> 0
        set(3, 32768, 0);        check("tie 1.5");                // 1.5 -> 2
        set(-3, 32768, 0);       check("negative tie 1.5");       // -1.5 -> -1
        set(1000, 65536, 0);     check("saturate high");
        set(-1000, 65536, 0);    check("saturate low");
        set(120, 65536, 20);     check("offset pushes over max");
        set(-(longint'(1) << (INPUT_BITS - 1)), (1 << SCALE_M_BITS) - 1, 0);  check("min input, max scale");
        set((longint'(1) << (INPUT_BITS - 1)) - 1, (1 << SCALE_M_BITS) - 1, 0); check("max input, max scale");

        // Random vectors, half in the range real layers use so most don't saturate
        for (int t = 0; t < NUM_RANDOM; t++) begin
            if (t % 2 == 0) begin
                set($signed(INPUT_BITS'($urandom())), $urandom(), $urandom());
            end else begin
                set($signed(15'($urandom())), $urandom_range(0, 1 << 10), $urandom());
            end
            check($sformatf("random %0d", t));
        end

        if (num_errors == 0) begin
            $display("QUANTIZED SCALE TB: PASS -- %0d tests, 0 errors", num_tests);
            $finish;
        end else begin
            $fatal(1, "QUANTIZED SCALE TB: FAIL -- %0d tests, %0d errors",
                   num_tests, num_errors);
        end
    end

endmodule

`endif  // _QUANTIZED_SCALE_TB_SV_
