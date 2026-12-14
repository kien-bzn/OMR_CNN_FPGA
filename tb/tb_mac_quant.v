`timescale 1ns / 1ps

module tb_mac_quant;

    reg                clk;
    reg                rst_n;
    reg                clear;
    reg                load_bias;
    reg                en;
    reg         [7:0]  pixel_in;
    reg  signed [7:0]  weight_in;
    reg  signed [7:0]  bias_in;
    reg         [4:0]  shift_amt;

    wire signed [23:0] acc_out;
    wire        [7:0]  act_out;

    // Instantiate DUTs
    mac_unit u_mac (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear     (clear),
        .load_bias (load_bias),
        .en        (en),
        .pixel_in  (pixel_in),
        .weight_in (weight_in),
        .bias_in   (bias_in),
        .acc_out   (acc_out)
    );

    quant_relu u_quant (
        .acc_in    (acc_out),
        .shift_amt (shift_amt),
        .act_out   (act_out)
    );

    // 100 MHz clock
    always #5 clk = ~clk;

    initial begin
        clk = 0; rst_n = 0; clear = 0; load_bias = 0; en = 0;
        pixel_in = 8'd0; weight_in = 8'sd0; bias_in = 8'sd0; shift_amt = 5'd7;

        #20 rst_n = 1;

        // ------------------------------------------------------------
        // Test 1: Unsigned pixel (255) * Signed weight (-2) + Bias (-10)
        // Expected acc = -520, Expected act_out (ReLU) = 0
        // ------------------------------------------------------------
        @(posedge clk);
        load_bias <= 1'b1; bias_in <= -8'sd10;
        @(posedge clk);
        load_bias <= 1'b0; en <= 1'b1; pixel_in <= 8'd255; weight_in <= -8'sd2;
        @(posedge clk);
        en <= 1'b0;
        #1;
        $display("[Test 1] acc = %0d (exp -520) | act = %0d (exp 0)", acc_out, act_out);

        // ------------------------------------------------------------
        // Test 2: Rounding & Normal Scaling (shift_amt = 7, divide by 128)
        // Load bias = 20, add (200 * 100) = 20020
        // 20020 / 128 = 156.406 -> rounds to 156
        // ------------------------------------------------------------
        @(posedge clk);
        load_bias <= 1'b1; bias_in <= 8'sd20;
        @(posedge clk);
        load_bias <= 1'b0; en <= 1'b1; pixel_in <= 8'd200; weight_in <= 8'sd100;
        @(posedge clk);
        en <= 1'b0;
        #1;
        $display("[Test 2] acc = %0d (exp 20020) | act = %0d (exp 156)", acc_out, act_out);

        // ------------------------------------------------------------
        // Test 3: Upper Saturation (> 255 clamps to 255)
        // Accumulate another (200 * 100) -> acc = 40020 -> 40020/128 = 312 -> 255
        // ------------------------------------------------------------
        @(posedge clk);
        en <= 1'b1; pixel_in <= 8'd200; weight_in <= 8'sd100;
        @(posedge clk);
        en <= 1'b0;
        #1;
        $display("[Test 3] acc = %0d (exp 40020) | act = %0d (exp 255)", acc_out, act_out);

        #20 $finish;
    end

endmodule