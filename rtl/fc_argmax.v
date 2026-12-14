`timescale 1ns / 1ps

module fc_argmax #(
	 parameter FC_W_FILE = "../weights/fc_weights.mem",
    parameter FC_B_FILE = "../weights/fc_bias.mem"
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,        // Pulse high after conv_pool_engine finishes
    output reg         done,         // High when class_out is valid
    output reg  [1:0]  class_out,    // Winning class index (0: filled, 1: empty, 2: crossed, 3: faint)

    // Read interface to Stage 3 feature buffer (196 x 12-bit unsigned)
    output wire [7:0]  feat_rd_addr, // 0..195 (CHW order)
    input  wire [11:0] feat_rd_data
);

    reg signed [7:0] fc_w [0:783];
    reg signed [7:0] fc_b [0:3];

    initial begin
        $readmemh(FC_W_FILE, fc_w);
        $readmemh(FC_B_FILE, fc_b);
    end

    localparam S_IDLE      = 3'd0,
               S_LOAD_BIAS = 3'd1,
               S_MAC       = 3'd2,
               S_CMP_CLASS = 3'd3,
               S_DONE      = 3'd4;

    reg [2:0] state;
    reg [1:0] cls_idx;
    reg [7:0] feat_idx;

    reg signed [25:0] best_score;
    reg        [1:0]  best_class;

    assign feat_rd_addr = feat_idx;
    wire [9:0] w_addr   = ({8'd0, cls_idx} * 10'd196) + {2'd0, feat_idx};

    reg                mac_clear;
    wire               mac_load_bias = (state == S_LOAD_BIAS);
    wire               mac_en        = (state == S_MAC);
    wire signed [25:0] mac_acc;

    mac_unit u_fc_mac (
        .clk        (clk),
        .rst_n      (rst_n),
        .clear      (mac_clear),
        .load_bias  (mac_load_bias),
        .en         (mac_en),
        .pixel_in   (feat_rd_data),
        .weight_in  (fc_w[w_addr]),
        .bias_in    (fc_b[cls_idx]),
        .bias_shift (4'd6),           // bias_2 << 6 to match scale 2^12
        .acc_out    (mac_acc)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            done       <= 1'b0;
            class_out  <= 2'd0;
            cls_idx    <= 2'd0;
            feat_idx   <= 8'd0;
            best_score <= -26'sd33554432; // Minimum 26-bit signed value
            best_class <= 2'd0;
            mac_clear  <= 1'b0;
        end else begin
            mac_clear <= 1'b0;

            case (state)
                S_IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        cls_idx    <= 2'd0;
                        feat_idx   <= 8'd0;
                        best_score <= -26'sd33554432;
                        best_class <= 2'd0;
                        state      <= S_LOAD_BIAS;
                    end
                end

                S_LOAD_BIAS: begin
                    feat_idx <= 8'd0;
                    state    <= S_MAC;
                end

                S_MAC: begin
                    if (feat_idx == 8'd195) begin
                        state <= S_CMP_CLASS;
                    end else begin
                        feat_idx <= feat_idx + 8'd1;
                    end
                end

                S_CMP_CLASS: begin
                    if (cls_idx == 2'd0 || mac_acc > best_score) begin
                        best_score <= mac_acc;
                        best_class <= cls_idx;
                    end

                    if (cls_idx == 2'd3) begin
                        class_out <= (mac_acc > best_score) ? cls_idx : best_class;
                        state     <= S_DONE;
                    end else begin
                        cls_idx <= cls_idx + 2'd1;
                        state   <= S_LOAD_BIAS;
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