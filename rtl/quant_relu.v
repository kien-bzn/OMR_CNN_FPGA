`timescale 1ns / 1ps

module quant_relu (
    input  wire signed [25:0] acc_in,     // 26-bit signed accumulator input (scale 2^14)
    input  wire        [4:0]  shift_amt,  // Right-shift scale factor (5'd8 for Q1.6)
    output reg         [11:0] act_out     // Quantized 12-bit unsigned activation (0..4095, scale 2^6)
);

    reg signed [26:0] rounded;
    reg signed [26:0] shifted;

    always @(*) begin
        if (acc_in <= 26'sd0) begin
            act_out = 12'd0;
        end else begin
            if (shift_amt > 5'd0)
                rounded = {acc_in[25], acc_in} + (27'sd1 <<< (shift_amt - 5'd1));
            else
                rounded = {acc_in[25], acc_in};

            shifted = rounded >>> shift_amt;

            if (shifted > 27'sd4095)
                act_out = 12'd4095;
            else
                act_out = shifted[11:0];
        end
    end

endmodule