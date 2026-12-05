// ================================================================
//
// Date  : Dec 5, 2026
// Author: Ishaan Parikh
//
// Testbench for the pixel row buffers. Streams a random image in
// raster order the way convolve_3x3_fsm does (write address and data
// one column behind the read) and checks that reading a column gives
// the pixels from the rows above it.
//
// ================================================================

`ifndef _ROW_BUFFERS_TB_SV_
`define _ROW_BUFFERS_TB_SV_

`include "rtl/quant_params.sv"

module row_buffers_tb;

    localparam int IMAGE_WIDTH  = 8;
    localparam int IMAGE_HEIGHT = 6;
    localparam int ROWS         = 2;
    localparam int COL_WIDTH    = $clog2(IMAGE_WIDTH);

    logic clk, rst_n;

    logic        [      COL_WIDTH-1:0] wr_addr, rd_addr;
    logic signed [ACTIVATION_BITS-1:0] wr_data;
    logic                              wr_en, rd_en;
    // wire, not logic: Icarus 12 leaves an unpacked array output port
    // connected to a logic variable at X
    wire  signed [ACTIVATION_BITS-1:0] rd_data [0:ROWS-1];

    row_buffers #(
        .IMAGE_WIDTH (IMAGE_WIDTH),
        .ROWS        (ROWS)
    ) dut (
        .clk     (clk),
        .rst_n   (rst_n),
        .wr_addr (wr_addr),
        .wr_data (wr_data),
        .wr_en   (wr_en),
        .rd_en   (rd_en),
        .rd_addr (rd_addr),
        .rd_data (rd_data)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    logic signed [ACTIVATION_BITS-1:0] image [0:IMAGE_HEIGHT-1][0:IMAGE_WIDTH-1];
    logic signed [ACTIVATION_BITS-1:0] held  [0:ROWS-1];

    integer num_tests, num_errors;

    task automatic check(input string name, input int i, input int want);
        num_tests = num_tests + 1;
        if (rd_data[i] !== ACTIVATION_BITS'(want)) begin
            num_errors = num_errors + 1;
            if (num_errors <= 20)
                $display("MISS %s | rd_data[%0d] got %0d want %0d", name, i, rd_data[i], want);
        end
    endtask

    // Read (r, c) this cycle and write the previous pixel one column behind
    task automatic stream_pixel(input int r, input int c, input int prev_r, input int prev_c);
        rd_en   = 1'b1;
        rd_addr = COL_WIDTH'(c);
        wr_en   = (prev_r >= 0);
        wr_addr = COL_WIDTH'(prev_c);
        wr_data = (prev_r >= 0) ? image[prev_r][prev_c] : '0;
        @(posedge clk);
        @(negedge clk);
        // Row 0 of the buffer holds the row above, row 1 the one above that
        for (int i = 0; i < ROWS; i++) begin
            if (r - 1 - i >= 0) begin
                check($sformatf("pixel (%0d, %0d)", r, c), i, image[r-1-i][c]);
            end
        end
    endtask

    initial begin
        num_tests  = 0;
        num_errors = 0;

        for (int r = 0; r < IMAGE_HEIGHT; r++) begin
            for (int c = 0; c < IMAGE_WIDTH; c++) begin
                image[r][c] = $urandom();
            end
        end

        rst_n = 1'b0;
        rd_en = 1'b0; wr_en = 1'b0;
        rd_addr = '0; wr_addr = '0; wr_data = '0;
        @(posedge clk);
        @(negedge clk);
        for (int i = 0; i < ROWS; i++) begin
            check("reset", i, 0);
        end
        rst_n = 1'b1;

        // Stream the image, the first pixel has nothing to write behind it
        for (int p = 0; p < IMAGE_HEIGHT * IMAGE_WIDTH; p++) begin
            stream_pixel(p / IMAGE_WIDTH, p % IMAGE_WIDTH,
                         (p == 0) ? -1 : (p - 1) / IMAGE_WIDTH,
                         (p == 0) ? 0  : (p - 1) % IMAGE_WIDTH);
        end

        // rd_en low holds rd_data
        for (int i = 0; i < ROWS; i++) begin
            held[i] = rd_data[i];
        end
        rd_en = 1'b0; wr_en = 1'b0;
        rd_addr = '0;
        @(posedge clk);
        @(negedge clk);
        for (int i = 0; i < ROWS; i++) begin
            check("rd_en low", i, held[i]);
        end

        // Reset clears rd_data
        rst_n = 1'b0;
        @(posedge clk);
        @(negedge clk);
        for (int i = 0; i < ROWS; i++) begin
            check("reset again", i, 0);
        end

        if (num_errors == 0) begin
            $display("ROW BUFFERS TB: PASS -- %0d tests, 0 errors", num_tests);
            $finish;
        end else begin
            $fatal(1, "ROW BUFFERS TB: FAIL -- %0d tests, %0d errors", num_tests, num_errors);
        end
    end

endmodule

`endif  // _ROW_BUFFERS_TB_SV_
