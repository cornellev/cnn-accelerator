// ================================================================
//
// Date  : Dec 5, 2026
// Author: Ishaan Parikh
//
// End-to-end testbench for the MNIST FPGA top level. Runs the
// hardcoded picture (rtl/mem/mnist-4.mem) through the network and
// checks the classified digit. Run from mnist/ so the mem paths load.
//
// ================================================================

`ifndef _MNIST_FPGA_FSM_TB_SV_
`define _MNIST_FPGA_FSM_TB_SV_

module mnist_fpga_fsm_tb;

    localparam int EXPECTED_DIGIT = 4;
    localparam int TIMEOUT_CYCLES = 20000;

    logic       clk, rst_n;
    logic       output_valid;
    logic [3:0] num_output;

    mnist_fpga_fsm dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .output_valid (output_valid),
        .num_output   (num_output)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer cycles, num_errors;

    initial begin
        num_errors = 0;
        rst_n = 1'b0;
        repeat (2) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;

        if (output_valid !== 1'b0) begin
            num_errors = num_errors + 1;
            $display("MISS output_valid high right after reset");
        end

        cycles = 0;
        while (output_valid !== 1'b1 && cycles < TIMEOUT_CYCLES) begin
            @(negedge clk);
            cycles = cycles + 1;
        end

        if (output_valid !== 1'b1) begin
            $fatal(1, "MNIST FPGA FSM TB: FAIL -- no output_valid after %0d cycles", cycles);
        end
        $display("Classified digit %0d after %0d cycles", num_output, cycles);

        if (num_output !== 4'(EXPECTED_DIGIT)) begin
            num_errors = num_errors + 1;
            $display("MISS got digit %0d, want %0d", num_output, EXPECTED_DIGIT);
        end

        // ST_DONE holds the result
        repeat (10) @(negedge clk);
        if (output_valid !== 1'b1 || num_output !== 4'(EXPECTED_DIGIT)) begin
            num_errors = num_errors + 1;
            $display("MISS result not held: valid=%0b digit=%0d", output_valid, num_output);
        end

        if (num_errors == 0) begin
            $display("MNIST FPGA FSM TB: PASS -- digit %0d", num_output);
            $finish;
        end else begin
            $fatal(1, "MNIST FPGA FSM TB: FAIL -- %0d errors", num_errors);
        end
    end

endmodule

`endif  // _MNIST_FPGA_FSM_TB_SV_
