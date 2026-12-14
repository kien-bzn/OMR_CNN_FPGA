`timescale 1ns / 1ps

module cnn_top #(
    parameter CONV_W_FILE = "../weights/conv_weights.mem",
    parameter CONV_B_FILE = "../weights/conv_bias.mem",
    parameter FC_W_FILE   = "../weights/fc_weights.mem",
    parameter FC_B_FILE   = "../weights/fc_bias.mem",
    parameter [4:0] CONV_SHIFT = 5'd8  // Matches max(0, (Sum_1 + 128) >>> 8)
)(
    input  wire       clk,
    input  wire       rst_n,

    // Streaming pixel input interface
    input  wire       image_start,
    input  wire       pixel_valid,
    input  wire [7:0] pixel_in,

    // Status & classification output interface
    output wire       busy,
    output reg        result_valid,
    output reg  [1:0] class_out
);

    localparam S_IDLE      = 3'd0,
               S_LOAD      = 3'd1,
               S_CONV_POOL = 3'd2,
               S_FC        = 3'd3,
               S_DONE      = 3'd4;

    reg [2:0] state;
    assign busy = (state != S_IDLE);

    wire allow_write = (state == S_IDLE) || (state == S_LOAD);
    wire buf_start   = allow_write && pixel_valid && image_start;
    wire buf_valid   = allow_write && pixel_valid;

    wire        img_loaded;
    wire [3:0]  win_row;
    wire [3:0]  win_col;
    wire [1:0]  kr;
    wire [1:0]  kc;
    wire [7:0]  win_pixel;

    reg         conv_start;
    wire        conv_done;

    reg         fc_start;
    wire        fc_done;
    wire [1:0]  fc_class_out;

    wire [7:0]  feat_rd_addr;
    wire [11:0] feat_rd_data;

    input_buffer u_input_buffer (
        .clk         (clk),
        .rst_n       (rst_n),
        .image_start (buf_start),
        .pixel_valid (buf_valid),
        .pixel_in    (pixel_in),
        .img_loaded  (img_loaded),
        .win_row     (win_row),
        .win_col     (win_col),
        .kr          (kr),
        .kc          (kc),
        .pixel_out   (win_pixel)
    );

    conv_pool_engine #(
        .CONV_W_FILE (CONV_W_FILE),
        .CONV_B_FILE (CONV_B_FILE)
    ) u_conv_pool (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (conv_start),
        .shift_amt    (CONV_SHIFT),
        .done         (conv_done),
        .win_row      (win_row),
        .win_col      (win_col),
        .kr           (kr),
        .kc           (kc),
        .pixel_in     (win_pixel),
        .feat_rd_addr (feat_rd_addr),
        .feat_rd_data (feat_rd_data)
    );

    fc_argmax #(
        .FC_W_FILE (FC_W_FILE),
        .FC_B_FILE (FC_B_FILE)
    ) u_fc_argmax (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (fc_start),
        .done         (fc_done),
        .class_out    (fc_class_out),
        .feat_rd_addr (feat_rd_addr),
        .feat_rd_data (feat_rd_data)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            conv_start   <= 1'b0;
            fc_start     <= 1'b0;
            result_valid <= 1'b0;
            class_out    <= 2'd0;
        end else begin
            conv_start   <= 1'b0;
            fc_start     <= 1'b0;
            result_valid <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (pixel_valid && image_start)
                        state <= S_LOAD;
                end

                S_LOAD: begin
                    if (img_loaded) begin
                        conv_start <= 1'b1;
                        state      <= S_CONV_POOL;
                    end
                end

                S_CONV_POOL: begin
                    if (conv_done) begin
                        fc_start <= 1'b1;
                        state    <= S_FC;
                    end
                end

                S_FC: begin
                    if (fc_done) begin
                        class_out <= fc_class_out;
                        state     <= S_DONE;
                    end
                end

                S_DONE: begin
                    result_valid <= 1'b1;
                    state        <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule