`timescale 1ns / 1ps

module tb_conv_pool;

    reg        clk;
    reg        rst_n;
    reg        image_start;
    reg        pixel_valid;
    reg  [7:0] pixel_in;
    wire       img_loaded;

    reg        conv_start;
    reg  [4:0] shift_amt;
    wire       conv_done;

    wire [3:0] win_row;
    wire [3:0] win_col;
    wire [1:0] kr;
    wire [1:0] kc;
    wire [7:0] win_pixel;

    reg  [7:0] feat_rd_addr;
    wire [7:0] feat_rd_data;

    integer i, fd;

    // Generate temporary .mem files before simulation starts
    initial begin
        fd = $fopen("test_conv_w.mem", "w");
        // Filter 0: nine +1s (01)
        for (i = 0; i < 9; i = i + 1) $fdisplay(fd, "01");
        // Filter 1: nine -2s (FE in 8-bit two's complement)
        for (i = 0; i < 9; i = i + 1) $fdisplay(fd, "FE");
        // Filter 2: nine +2s (02)
        for (i = 0; i < 9; i = i + 1) $fdisplay(fd, "02");
        // Filter 3: nine +3s (03)
        for (i = 0; i < 9; i = i + 1) $fdisplay(fd, "03");
        $fclose(fd);

        fd = $fopen("test_conv_b.mem", "w");
        $fdisplay(fd, "00"); // Bias 0 = 0
        $fdisplay(fd, "05"); // Bias 1 = +5
        $fdisplay(fd, "0A"); // Bias 2 = +10
        $fdisplay(fd, "F6"); // Bias 3 = -10
        $fclose(fd);
    end

    input_buffer u_in_buf (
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
        .pixel_out   (win_pixel)
    );

    conv_pool_engine #(
        .CONV_W_FILE ("test_conv_w.mem"),
        .CONV_B_FILE ("test_conv_b.mem")
    ) u_conv_pool (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (conv_start),
        .shift_amt    (shift_amt),
        .done         (conv_done),
        .win_row      (win_row),
        .win_col      (win_col),
        .kr           (kr),
        .kc           (kc),
        .pixel_in     (win_pixel),
        .feat_rd_addr (feat_rd_addr),
        .feat_rd_data (feat_rd_data)
    );

    always #5 clk = ~clk;

    initial begin
        clk = 0; rst_n = 0; image_start = 0; pixel_valid = 0; pixel_in = 0;
        conv_start = 0; shift_amt = 5'd0; feat_rd_addr = 8'd0;

        #25 rst_n = 1;

        // 1. Stream 256 pixels all equal to 10
        for (i = 0; i < 256; i = i + 1) begin
            @(posedge clk);
            pixel_valid <= 1'b1;
            image_start <= (i == 0) ? 1'b1 : 1'b0;
            pixel_in    <= 8'd10;
        end
        @(posedge clk);
        pixel_valid <= 1'b0;
        image_start <= 1'b0;

        // 2. Pulse conv_start and wait for conv_done
        @(posedge clk);
        conv_start <= 1'b1;
        @(posedge clk);
        conv_start <= 1'b0;

        wait (conv_done == 1'b1);
        @(posedge clk);

        // 3. Read back sample features from each of the 4 channels
        // Ch 0 (addr 0):   9*(10*1) + 0   = 90
        // Ch 1 (addr 49):  9*(10*-2) + 5  = -175 -> ReLU = 0
        // Ch 2 (addr 98):  9*(10*2) + 10  = 190
        // Ch 3 (addr 195): 9*(10*3) - 10  = 260  -> Clamped = 255
        feat_rd_addr = 8'd0;   #1; $display("[Ch0 addr 0]   feat = %0d (exp 90)",  feat_rd_data);
        feat_rd_addr = 8'd49;  #1; $display("[Ch1 addr 49]  feat = %0d (exp 0)",   feat_rd_data);
        feat_rd_addr = 8'd98;  #1; $display("[Ch2 addr 98]  feat = %0d (exp 190)", feat_rd_data);
        feat_rd_addr = 8'd195; #1; $display("[Ch3 addr 195] feat = %0d (exp 255)", feat_rd_data);

        #20 $finish;
    end

endmodule