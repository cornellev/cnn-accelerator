// ================================================================
//
// Date  : Nov 21, 2026
// Author: Ishaan Parikh
//
// Testbench for the max pooling unit using a reference model
// with directed and random  vectors.
//
//
// ================================================================

`include "rtl/quant_params.sv"

module max_pooling_tb;

    localparam int NUM_RANDOM = 1000;

    logic signed [ACTIVATION_BITS-1:0] p1, p2, p3, p4;
    logic signed [ACTIVATION_BITS-1:0] max_pixel;

    max_pooling dut (
        .input_pixel_1 (p1),
        .input_pixel_2 (p2),
        .input_pixel_3 (p3),
        .input_pixel_4 (p4),

        .max_pixel     (max_pixel)
    );

    integer num_tests, num_errors;

    //reference model
    function automatic logic signed [ACTIVATION_BITS-1:0] expected_max();
        logic signed [ACTIVATION_BITS-1:0] m;
        m = p1;
        if (m < p2) begin
            m = p2;
        end
        if (m < p3) begin
            m = p3;
        end
        if (m < p4) begin
            m = p4;
        end
        return m;
    endfunction

    //Helper to set inputs easily
    task automatic set(input int a, input int b, input int c, input int d);
        p1 = ACTIVATION_BITS'(a);
        p2 = ACTIVATION_BITS'(b);
        p3 = ACTIVATION_BITS'(c);
        p4 = ACTIVATION_BITS'(d);
    endtask

    task automatic check(input string name);
        logic signed [ACTIVATION_BITS-1:0] expected_value;
        #1;
        expected_value = expected_max();
        num_tests = num_tests + 1;
        if (max_pixel !== expected_value) begin
            num_errors = num_errors + 1;
            if (num_errors <= 20)
                $display("MISS %s | in %0d %0d %0d %0d | got %0d | want %0d",
                         name, p1, p2, p3, p4, max_pixel, expected_value);
        end
    endtask

    initial begin
        num_tests  = 0;
        num_errors = 0;

        // directed
        set(0, 0, 0, 0);           check("all zeros");
        set(-128, -128, -128, -128); check("all min");
        set(127, 127, 127, 127);   check("all max");
        set(-128, 127, -128, -128); check("min and max");
        set(-1, -2, -3, -4);       check("all negative");
        set(5, 5, 3, 3);           check("tie");

        // Max in each position
        for (int p = 0; p < 4; p++) begin
            set(-5, -5, -5, -5);
            case (p)
                0: p1 = 100;
                1: p2 = 100;
                2: p3 = 100;
                3: p4 = 100;
            endcase
            check($sformatf("max at %0d", p + 1));
        end

        // Random vectors
        for (int t = 0; t < NUM_RANDOM; t++) begin
            set($urandom(), $urandom(), $urandom(), $urandom());
            check($sformatf("random %0d", t));
        end

        if (num_errors == 0) begin
            $display("MAX POOLING TB: PASS -- %0d tests, 0 errors", num_tests);
            $finish;
        end else begin
            $fatal(1, "MAX POOLING TB: FAIL -- %0d tests, %0d errors", num_tests, num_errors);
        end
    end

endmodule
