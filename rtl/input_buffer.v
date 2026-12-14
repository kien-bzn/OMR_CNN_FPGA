`timescale 1ns / 1ps

module input_buffer (
    input  wire       clk,
    input  wire       rst_n,

    // Write interface (from top-level pixel stream)
    input  wire       image_start,   // High on first pixel (pixel 0) of a new 16x16 image
    input  wire       pixel_valid,   // High when pixel_in is valid
    input  wire [7:0] pixel_in,      // 8-bit unsigned pixel (0 = paper, 255 = dark ink)
    output reg        img_loaded,    // Pulses/stays high once all 256 pixels are stored

    // Read interface (from Conv2D controller)
    input  wire [3:0] win_row,       // Output row (0..13)
    input  wire [3:0] win_col,       // Output col (0..13)
    input  wire [1:0] kr,            // Kernel row offset (0..2)
    input  wire [1:0] kc,            // Kernel col offset (0..2)
    output wire [7:0] pixel_out      // Selected pixel inside the 3x3 window
);

    // 256 x 8-bit internal image buffer (16x16 row-major)
    reg [7:0] img_mem [0:255];
    reg [7:0] wr_addr;

    // ----------------------------------------------------------------
    // Write Logic: Sequential capture of 256 pixels
    // ----------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_addr    <= 8'd0;
            img_loaded <= 1'b0;
        end else if (pixel_valid) begin
            if (image_start) begin
                img_mem[8'd0] <= pixel_in;
                wr_addr       <= 8'd1;
                img_loaded    <= 1'b0;
            end else begin
                img_mem[wr_addr] <= pixel_in;
                if (wr_addr == 8'd255) begin
                    wr_addr    <= 8'd0;
                    img_loaded <= 1'b1;
                end else begin
                    wr_addr <= wr_addr + 8'd1;
                end
            end
        end
    end

    // ----------------------------------------------------------------
    // Read Logic: 2D (row, col) -> 1D flat address ((win_row+kr)*16 + (win_col+kc))
    // ----------------------------------------------------------------
    wire [3:0] abs_row = win_row + {2'b00, kr};
    wire [3:0] abs_col = win_col + {2'b00, kc};
    wire [7:0] rd_addr = {abs_row, abs_col}; // Multiply by 16 is a 4-bit left shift

    assign pixel_out = img_mem[rd_addr];

endmodule