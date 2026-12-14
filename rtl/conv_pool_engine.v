`timescale 1ns / 1ps

module conv_pool_engine #(
    parameter CONV_W_FILE = "../weights/conv_weights.mem",
    parameter CONV_B_FILE = "../weights/conv_bias.mem"

)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,        // Pulse high to start Conv2D + ReLU + MaxPool
    input  wire [4:0]  shift_amt,    // Quantization right-shift (default 5'd8)
    output reg         done,         // High when all 196 pooled features are ready

    // Interface to input_buffer
    output wire [3:0]  win_row,
    output wire [3:0]  win_col,
    output wire [1:0]  kr,
    output wire [1:0]  kc,
    input  wire [7:0]  pixel_in,

    // Read interface for Stage 4 (FC layer reads the 196 x 12-bit pooled features)
    input  wire [7:0]  feat_rd_addr, // 0..195 (CHW order: f*49 + pr*7 + pc)
    output wire [11:0] feat_rd_data
);

    reg signed [7:0] conv_w [0:35];
    reg signed [7:0] conv_b [0:3];

    initial begin
        $readmemh(CONV_W_FILE, conv_w);
        $readmemh(CONV_B_FILE, conv_b);
    end

    // Output Feature Buffer: 7 x 7 x 4 = 196 x 12-bit unsigned (CHW layout)
    reg [11:0] feat_mem [0:195];
    assign feat_rd_data = feat_mem[feat_rd_addr];

    localparam S_IDLE      = 3'd0,
               S_LOAD_BIAS = 3'd1,
               S_MAC       = 3'd2,
               S_QUANT_CMP = 3'd3,
               S_WRITE_MAX = 3'd4,
               S_DONE      = 3'd5;

    reg [2:0]  state;
    reg [1:0]  f_idx;
    reg [2:0]  pr;
    reg [2:0]  pc;
    reg [1:0]  sub;
    reg [3:0]  k_idx;
    reg [11:0] max_val;

    reg [1:0] kr_reg, kc_reg;
    always @(*) begin
        case (k_idx)
            4'd0: begin kr_reg = 2'd0; kc_reg = 2'd0; end
            4'd1: begin kr_reg = 2'd0; kc_reg = 2'd1; end
            4'd2: begin kr_reg = 2'd0; kc_reg = 2'd2; end
            4'd3: begin kr_reg = 2'd1; kc_reg = 2'd0; end
            4'd4: begin kr_reg = 2'd1; kc_reg = 2'd1; end
            4'd5: begin kr_reg = 2'd1; kc_reg = 2'd2; end
            4'd6: begin kr_reg = 2'd2; kc_reg = 2'd0; end
            4'd7: begin kr_reg = 2'd2; kc_reg = 2'd1; end
            default: begin kr_reg = 2'd2; kc_reg = 2'd2; end
        endcase
    end

    assign kr      = kr_reg;
    assign kc      = kc_reg;
    assign win_row = {pr, 1'b0} + {3'b000, sub[1]};
    assign win_col = {pc, 1'b0} + {3'b000, sub[0]};

    wire [5:0] w_addr  = (f_idx * 6'd9) + {2'b00, k_idx};
    wire [7:0] wr_addr = (f_idx * 8'd49) + ({5'd0, pr} * 8'd7) + {5'd0, pc};

    reg                mac_clear;
    wire               mac_load_bias = (state == S_LOAD_BIAS);
    wire               mac_en        = (state == S_MAC);
    wire signed [25:0] mac_acc;
    wire        [11:0] quant_act;

    mac_unit u_conv_mac (
        .clk        (clk),
        .rst_n      (rst_n),
        .clear      (mac_clear),
        .load_bias  (mac_load_bias),
        .en         (mac_en),
        .pixel_in   ({4'd0, pixel_in}),
        .weight_in  (conv_w[w_addr]),
        .bias_in    (conv_b[f_idx]),
        .bias_shift (4'd8),           // bias_1 << 8 to match scale 2^14
        .acc_out    (mac_acc)
    );

    quant_relu u_conv_quant (
        .acc_in    (mac_acc),
        .shift_amt (shift_amt),
        .act_out   (quant_act)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= S_IDLE;
            done      <= 1'b0;
            f_idx     <= 2'd0;
            pr        <= 3'd0;
            pc        <= 3'd0;
            sub       <= 2'd0;
            k_idx     <= 4'd0;
            max_val   <= 12'd0;
            mac_clear <= 1'b0;
        end else begin
            mac_clear <= 1'b0;

            case (state)
                S_IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        f_idx   <= 2'd0;
                        pr      <= 3'd0;
                        pc      <= 3'd0;
                        sub     <= 2'd0;
                        k_idx   <= 4'd0;
                        max_val <= 12'd0;
                        state   <= S_LOAD_BIAS;
                    end
                end

                S_LOAD_BIAS: begin
                    k_idx <= 4'd0;
                    state <= S_MAC;
                end

                S_MAC: begin
                    if (k_idx == 4'd8) begin
                        state <= S_QUANT_CMP;
                    end else begin
                        k_idx <= k_idx + 4'd1;
                    end
                end

                S_QUANT_CMP: begin
                    if (sub == 2'd0 || quant_act > max_val)
                        max_val <= quant_act;

                    if (sub == 2'd3) begin
                        state <= S_WRITE_MAX;
                    end else begin
                        sub   <= sub + 2'd1;
                        state <= S_LOAD_BIAS;
                    end
                end

                S_WRITE_MAX: begin
                    feat_mem[wr_addr] <= max_val;
                    sub               <= 2'd0;
                    max_val           <= 12'd0;

                    if (pc == 3'd6) begin
                        pc <= 3'd0;
                        if (pr == 3'd6) begin
                            pr <= 3'd0;
                            if (f_idx == 2'd3) begin
                                state <= S_DONE;
                            end else begin
                                f_idx <= f_idx + 2'd1;
                                state <= S_LOAD_BIAS;
                            end
                        end else begin
                            pr    <= pr + 3'd1;
                            state <= S_LOAD_BIAS;
                        end
                    end else begin
                        pc    <= pc + 3'd1;
                        state <= S_LOAD_BIAS;
                    end
                end

                S_DONE: begin
                    done <= 1'b1;
                    if (!start)
                        state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule