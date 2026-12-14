`timescale 1ns / 1ps

module tb_input_buffer;

    reg        clk;
    reg        rst_n;
    reg        image_start;
    reg        pixel_valid;
    reg  [7:0] pixel_in;
    wire       img_loaded;

    reg  [3:0] win_row;
    reg  [3:0] win_col;
    reg  [1:0] kr;
    reg  [1:0] kc;
    wire [7:0] pixel_out;

    integer i, r, c;

    input_buffer u_buf (
        .clk         (clk),
        .rst_n       (rst_n),
        .image_start (image_start),
        .pixel_valid (pixel_valid),
        .pixel_in    (pixel_in),
        .img_loaded  (img_loaded),
        .win_row     (win_row),
        .win_col     (win_col),
        .kr          (kr),
        .kc          (kc),
        .pixel_out   (pixel_out)
    );

    always #5 clk = ~clk;

    initial begin
        clk = 0; rst_n = 0; image_start = 0; pixel_valid = 0; pixel_in = 0;
        win_row = 0; win_col = 0; kr = 0; kc = 0;

        #20 rst_n = 1;

        // Stream 256 pixels: value = index (0..255)
        for (i = 0; i < 256; i = i + 1) begin
            @(posedge clk);
            pixel_valid <= 1'b1;
            image_start <= (i == 0) ? 1'b1 : 1'b0;
            pixel_in    <= i[7:0];
        end

        @(posedge clk);
        pixel_valid <= 1'b0;
        image_start <= 1'b0;
        #1;
        $display("[Load Check] img_loaded = %b (exp 1)", img_loaded);

        // Read bottom-right 3x3 window: win_row = 13, win_col = 13
        // Covers rows 13..15, cols 13..15 -> expected values:
        // 221, 222, 223 / 237, 238, 239 / 253, 254, 255
        win_row = 4'd13;
        win_col = 4'd13;
        for (r = 0; r < 3; r = r + 1) begin
            for (c = 0; c < 3; c = c + 1) begin
                kr = r[1:0];
                kc = c[1:0];
                #1;
                $display("[Window (13,13) + (%0d,%0d)] pixel_out = %0d (exp %0d)",
                         r, c, pixel_out, (13 + r)*16 + (13 + c));
            end
        end

        #20 $finish;
    end

endmodule