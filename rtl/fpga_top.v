`timescale 1ns / 1ps

module fpga_top (
    input  wire       clk,          // 50 MHz onboard oscillator
    input  wire       rst_n,        // Active-low pushbutton reset
    input  wire       uart_rx_pin,  // Connect to USB-TTL TXD
    output wire       uart_tx_pin,  // Connect to USB-TTL RXD
    output reg  [1:0] led_class,    // Onboard LEDs showing last predicted class (0..3)
    output wire       led_busy      // High while CNN is computing
);

    // Avalon-ST RX signals (from RS-232 IP)
    wire [7:0] rx_data;
    wire       rx_valid;
    wire       rx_ready;
    wire       rx_error;

    // Avalon-ST TX signals (to RS-232 IP)
    reg  [7:0] tx_data;
    reg        tx_valid;
    wire       tx_ready;

    // Packet framing FSM states
    localparam S_WAIT_SYNC = 3'd0,
               S_ID_HI     = 3'd1,
               S_ID_LO     = 3'd2,
               S_PIXELS    = 3'd3,
               S_WAIT_CNN  = 3'd4,
               S_TX_0      = 3'd5,
               S_TX_1      = 3'd6,
               S_TX_2      = 3'd7;

    reg [2:0] state;
    reg       tx_byte3_pending;
    reg [7:0] id_hi;
    reg [7:0] id_lo;
    reg [7:0] pixel_cnt;
    reg [1:0] latched_class;

    // Accept incoming UART bytes whenever we are not mid-inference or mid-reply
    assign rx_ready = (state == S_WAIT_SYNC) ||
                      (state == S_ID_HI)     ||
                      (state == S_ID_LO)     ||
                      (state == S_PIXELS);

    wire rx_fire = rx_valid && rx_ready;
    wire tx_fire = tx_valid && tx_ready;

    // CNN interface wires
    wire       cnn_image_start = (state == S_PIXELS) && rx_fire && (pixel_cnt == 8'd0);
    wire       cnn_pixel_valid = (state == S_PIXELS) && rx_fire;
    wire [7:0] cnn_pixel_in    = rx_data;
    wire       cnn_busy;
    wire       cnn_result_valid;
    wire [1:0] cnn_class_out;

    assign led_busy = cnn_busy;

    // 1. Platform Designer RS-232 UART IP (Streaming Mode)
    //    Check quartus/uart_sys/uart_sys_inst.v if your exported port names differ.
    uart_sys u_uart (
        .clk_clk        (clk),
        .reset_reset_n  (rst_n),
        .uart_ext_RXD   (uart_rx_pin),
        .uart_ext_TXD   (uart_tx_pin),
        .uart_rx_data   (rx_data),
        .uart_rx_valid  (rx_valid),
        .uart_rx_ready  (rx_ready),
        .uart_rx_error  (rx_error),
        .uart_tx_data   (tx_data),
        .uart_tx_valid  (tx_valid),
        .uart_tx_ready  (tx_ready),
        .uart_tx_error  (1'b0)
    );

    // 2. Your Verified CNN Accelerator
    cnn_top #(
        .CONV_W_FILE ("../weights/conv_weights.mem"),
        .CONV_B_FILE ("../weights/conv_bias.mem"),
        .FC_W_FILE   ("../weights/fc_weights.mem"),
        .FC_B_FILE   ("../weights/fc_bias.mem"),
        .CONV_SHIFT  (5'd8)
    ) u_cnn (
        .clk          (clk),
        .rst_n        (rst_n),
        .image_start  (cnn_image_start),
        .pixel_valid  (cnn_pixel_valid),
        .pixel_in     (cnn_pixel_in),
        .busy         (cnn_busy),
        .result_valid (cnn_result_valid),
        .class_out    (cnn_class_out)
    );

    // 3. Framing & Stop-and-Wait Control FSM
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state            <= S_WAIT_SYNC;
            tx_byte3_pending <= 1'b0;
            id_hi            <= 8'd0;
            id_lo            <= 8'd0;
            pixel_cnt        <= 8'd0;
            latched_class    <= 2'd0;
            led_class        <= 2'd0;
        end else begin
            case (state)
                S_WAIT_SYNC: begin
                    tx_byte3_pending <= 1'b0;
                    if (rx_fire && (rx_data == 8'hAA))
                        state <= S_ID_HI;
                end

                S_ID_HI: begin
                    if (rx_fire) begin
                        id_hi <= rx_data;
                        state <= S_ID_LO;
                    end
                end

                S_ID_LO: begin
                    if (rx_fire) begin
                        id_lo     <= rx_data;
                        pixel_cnt <= 8'd0;
                        state     <= S_PIXELS;
                    end
                end

                S_PIXELS: begin
                    if (rx_fire) begin
                        if (pixel_cnt == 8'd255) begin
                            pixel_cnt <= 8'd0;
                            state     <= S_WAIT_CNN;
                        end else begin
                            pixel_cnt <= pixel_cnt + 8'd1;
                        end
                    end
                end

                S_WAIT_CNN: begin
                    if (cnn_result_valid) begin
                        latched_class <= cnn_class_out;
                        led_class     <= cnn_class_out;
                        state         <= S_TX_0;
                    end
                end

                S_TX_0: begin // Send 0x55 ACK
                    if (tx_fire) state <= S_TX_1;
                end

                S_TX_1: begin // Send ID_HI
                    if (tx_fire) state <= S_TX_2;
                end

                S_TX_2: begin // Send ID_LO, then CLASS_OUT
                    if (tx_fire) begin
                        if (!tx_byte3_pending) begin
                            tx_byte3_pending <= 1'b1;
                        end else begin
                            tx_byte3_pending <= 1'b0;
                            state            <= S_WAIT_SYNC;
                        end
                    end
                end

                default: state <= S_WAIT_SYNC;
            endcase
        end
    end

    // Combinational TX multiplexer for the 4-byte response [0x55, ID_HI, ID_LO, CLASS]
    always @(*) begin
        tx_valid = 1'b0;
        tx_data  = 8'h00;
        case (state)
            S_TX_0: begin
                tx_valid = 1'b1;
                tx_data  = 8'h55;
            end
            S_TX_1: begin
                tx_valid = 1'b1;
                tx_data  = id_hi;
            end
            S_TX_2: begin
                tx_valid = 1'b1;
                tx_data  = tx_byte3_pending ? {6'd0, latched_class} : id_lo;
            end
            default: begin
                tx_valid = 1'b0;
                tx_data  = 8'h00;
            end
        endcase
    end

endmodule