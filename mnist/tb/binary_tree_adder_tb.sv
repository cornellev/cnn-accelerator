// ================================================================
//
// Date  : Dec 1, 2026
// Author: Ishaan Parikh
//
// Testbench for the binary tree adder using a reference model with
// directed and random vectors. Checks a padded size (N = 49) and a
// power of two (N = 8).
//
// ================================================================

`ifndef _BINARY_TREE_ADDER_TB_SV_
`define _BINARY_TREE_ADDER_TB_SV_

`include "rtl/quant_params.sv"

module binary_tree_adder_tb;

    localparam int N_PAD  = 49;
    localparam int N_POW2 = 8;
    localparam int IN_BITS = ACTIVATION_BITS + WEIGHT_BITS;
    localparam int NUM_RANDOM = 1000;

    logic signed [IN_BITS-1:0] addends [0:N_PAD-1];
    logic signed [IN_BITS-1:0] addends_pow2 [0:N_POW2-1];
    logic signed [IN_BITS+$clog2(N_PAD)-1:0]  sum_pad;
    logic signed [IN_BITS+$clog2(N_POW2)-1:0] sum_pow2;

    // The N = 8 adder uses the first 8 addends
    always_comb begin
        for (int i = 0; i < N_POW2; i++) begin
            addends_pow2[i] = addends[i];
        end
    end

    binary_tree_adder #(
        .N       (N_PAD),
        .IN_BITS (IN_BITS)
    ) dut_pad (
        .addends (addends),
        .sum     (sum_pad)
    );

    binary_tree_adder #(
        .N       (N_POW2),
        .IN_BITS (IN_BITS)
    ) dut_pow2 (
        .addends (addends_pow2),
        .sum     (sum_pow2)
    );

    integer num_tests, num_errors;

    //Reference model
    function automatic int expected_sum(input int n);
        int sum;
        sum = 0;
        for (int i = 0; i < n; i++) begin
            sum = sum + addends[i];
        end
        return sum;
    endfunction

    task automatic check(input string name);
        int want_pad, want_pow2;
        #1;
        want_pad  = expected_sum(N_PAD);
        want_pow2 = expected_sum(N_POW2);
        num_tests = num_tests + 1;
        if (sum_pad !== want_pad || sum_pow2 !== want_pow2) begin
            num_errors = num_errors + 1;
            if (num_errors <= 20)
                $display("MISS %s | N=%0d got %0d want %0d | N=%0d got %0d want %0d",
                         name, N_PAD, sum_pad, want_pad, N_POW2, sum_pow2, want_pow2);
        end
    endtask

    task automatic fill(input int value);
        for (int i = 0; i < N_PAD; i++) begin
            addends[i] = IN_BITS'(value);
        end
    endtask

    initial begin
        num_tests  = 0;
        num_errors = 0;

        // directed
        fill(0);       check("all zeros");
        fill(1);       check("all ones");
        fill(-1);      check("all negative ones");
        fill(32767);   check("all max");   // 49 * 32767
        fill(-32768);  check("all min");   // 49 * -32768

        // One addend at a time, checks every leaf is connected
        for (int p = 0; p < N_PAD; p++) begin
            fill(0);
            addends[p] = IN_BITS'(p + 1);
            check($sformatf("only addend %0d", p));
        end

        // Random vectors
        for (int t = 0; t < NUM_RANDOM; t++) begin
            for (int i = 0; i < N_PAD; i++) begin
                addends[i] = $urandom();
            end
            check($sformatf("random %0d", t));
        end

        if (num_errors == 0) begin
            $display("BINARY TREE ADDER TB: PASS -- %0d tests, 0 errors", num_tests);
            $finish;
        end else begin
            $fatal(1, "BINARY TREE ADDER TB: FAIL -- %0d tests, %0d errors",
                   num_tests, num_errors);
        end
    end

endmodule

`endif  // _BINARY_TREE_ADDER_TB_SV_
