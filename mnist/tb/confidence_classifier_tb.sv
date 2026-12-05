// ================================================================
//
// Date  : Dec 3, 2026
// Author: Ishaan Parikh
//
// Testbench for the confidence classifier using a reference model.
// Each test raises in_classification_state, waits for num_valid and
// compares num_output with the argmax of (W a + bias) * scale.
//
// ================================================================

`ifndef _CONFIDENCE_CLASSIFIER_TB_SV_
`define _CONFIDENCE_CLASSIFIER_TB_SV_

`include "rtl/quant_params.sv"

module confidence_classifier_tb;

    localparam int N           = 49;
    localparam int ROW_WIDTH   = 784;
    localparam int NUM_CLASSES = 10;
    localparam int NUM_CHUNKS  = ROW_WIDTH / N;
    // Cycles from start to num_valid: leave IDLE, one per chunk, ADDITION, COMPARISON
    localparam int LATENCY     = NUM_CHUNKS + 3;
    localparam int NUM_RANDOM  = 50;

    logic clk, rst_n;
    logic in_classification_state;

    logic signed [ACTIVATION_BITS-1:0] flattened_last_layer [0:ROW_WIDTH-1];
    logic signed [    WEIGHT_BITS-1:0] weights              [0:NUM_CLASSES-1][0:ROW_WIDTH-1];
    logic signed [      BIAS_BITS-1:0] bias                 [0:NUM_CLASSES-1];
    logic        [   SCALE_M_BITS-1:0] quant_scale_mult     [0:NUM_CLASSES-1];

    logic       num_valid;
    logic [3:0] num_output;

    confidence_classifier #(
        .N           (N),
        .ROW_WIDTH   (ROW_WIDTH),
        .NUM_CLASSES (NUM_CLASSES)
    ) dut (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .in_classification_state (in_classification_state),
        .flattened_last_layer    (flattened_last_layer),
        .weights                 (weights),
        .bias                    (bias),
        .quant_scale_mult        (quant_scale_mult),
        .num_valid               (num_valid),
        .num_output              (num_output)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer num_tests, num_errors;

    //Reference model: first class with the highest scaled score
    function automatic int expected_class();
        longint score, best_score;
        int best;
        best = 0;
        for (int k = 0; k < NUM_CLASSES; k++) begin
            score = bias[k];
            for (int i = 0; i < ROW_WIDTH; i++) begin
                score = score + flattened_last_layer[i] * weights[k][i];
            end
            score = score * longint'(quant_scale_mult[k]);
            if (k == 0 || score > best_score) begin
                best_score = score;
                best = k;
            end
        end
        return best;
    endfunction

    // Run one classification and check the digit and the latency
    task automatic classify(input string name);
        int want, cycles;
        want = expected_class();
        num_tests = num_tests + 1;
        @(negedge clk);
        in_classification_state = 1'b1;
        cycles = 0;
        while (!num_valid && cycles < 10 * LATENCY) begin
            @(negedge clk);
            cycles = cycles + 1;
        end
        in_classification_state = 1'b0;
        if (!num_valid || num_output !== 4'(want) || cycles != LATENCY) begin
            num_errors = num_errors + 1;
            if (num_errors <= 20)
                $display("MISS %s | valid=%0b got %0d want %0d | %0d cycles, want %0d",
                         name, num_valid, num_output, want, cycles, LATENCY);
        end
        // num_valid is a one-cycle pulse
        @(negedge clk);
        if (num_valid !== 1'b0) begin
            num_errors = num_errors + 1;
            $display("MISS %s | num_valid held for more than one cycle", name);
        end
    endtask

    task automatic fill(input int activation, input int weight);
        for (int i = 0; i < ROW_WIDTH; i++) begin
            flattened_last_layer[i] = ACTIVATION_BITS'(activation);
            for (int k = 0; k < NUM_CLASSES; k++) begin
                weights[k][i] = WEIGHT_BITS'(weight);
            end
        end
        for (int k = 0; k < NUM_CLASSES; k++) begin
            bias[k]             = '0;
            quant_scale_mult[k] = SCALE_M_BITS'(1000);
        end
    endtask

    initial begin
        num_tests  = 0;
        num_errors = 0;

        rst_n = 1'b0;
        in_classification_state = 1'b0;
        fill(0, 0);
        repeat (2) @(posedge clk);
        rst_n = 1'b1;

        // directed: all scores equal, the first class wins
        classify("all zeros");

        // One class wins from its weights
        for (int d = 0; d < NUM_CLASSES; d++) begin
            fill(1, 0);
            for (int i = 0; i < ROW_WIDTH; i++) begin
                weights[d][i] = 1;
            end
            classify($sformatf("weights pick %0d", d));
        end

        // One class wins from its bias
        for (int d = 0; d < NUM_CLASSES; d++) begin
            fill(1, 1);
            bias[d] = 1;
            classify($sformatf("bias picks %0d", d));
        end

        // The scale changes the winner: class 2 has the bigger sum, class 7 the bigger score
        fill(1, 0);
        for (int i = 0; i < ROW_WIDTH; i++) begin
            weights[2][i] = 2;
            weights[7][i] = 1;
        end
        quant_scale_mult[2] = 1000;
        quant_scale_mult[7] = 3000;
        classify("scale picks 7");

        // Only the last chunk differs, checks every chunk is summed
        fill(1, 1);
        for (int i = ROW_WIDTH - N; i < ROW_WIDTH; i++) begin
            weights[5][i] = 2;
        end
        classify("last chunk picks 5");

        // Random vectors
        for (int t = 0; t < NUM_RANDOM; t++) begin
            for (int i = 0; i < ROW_WIDTH; i++) begin
                flattened_last_layer[i] = $urandom();
                for (int k = 0; k < NUM_CLASSES; k++) begin
                    weights[k][i] = $urandom();
                end
            end
            for (int k = 0; k < NUM_CLASSES; k++) begin
                bias[k]             = $signed(20'($urandom()));
                quant_scale_mult[k] = $urandom_range(1, (1 << SCALE_M_BITS) - 1);
            end
            classify($sformatf("random %0d", t));
        end

        if (num_errors == 0) begin
            $display("CONFIDENCE CLASSIFIER TB: PASS -- %0d tests, 0 errors", num_tests);
            $finish;
        end else begin
            $fatal(1, "CONFIDENCE CLASSIFIER TB: FAIL -- %0d tests, %0d errors",
                   num_tests, num_errors);
        end
    end

endmodule

`endif  // _CONFIDENCE_CLASSIFIER_TB_SV_
