`timescale 1ns / 1ps

module mac_unit (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,      // Synchronous clear to 0
    input  wire               load_bias,  // Load sign-extended (bias_in <<< bias_shift)
    input  wire               en,         // Multiply-accumulate enable
    input  wire        [11:0] pixel_in,   // Unsigned 12-bit input (0..255 for img, 0..4095 for pool)
    input  wire signed [7:0]  weight_in,  // Signed 8-bit weight (-128..127, Q1.6)
    input  wire signed [7:0]  bias_in,    // Signed 8-bit bias (-128..127, Q1.6)
    input  wire        [3:0]  bias_shift, // Left shift for bias alignment (8 for Conv2D, 6 for FC)
    output reg  signed [25:0] acc_out     // 26-bit signed accumulator
);

    wire signed [12:0] pixel_signed;
    wire signed [20:0] product;
    wire signed [25:0] bias_aligned;

    assign pixel_signed = $signed({1'b0, pixel_in});
    assign product      = pixel_signed * weight_in;
    assign bias_aligned = ({{18{bias_in[7]}}, bias_in}) <<< bias_shift;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out <= 26'sd0;
        end else if (clear) begin
            acc_out <= 26'sd0;
        end else if (load_bias) begin
            acc_out <= bias_aligned;
        end else if (en) begin
            acc_out <= acc_out + {{5{product[20]}}, product};
        end
    end

endmodule