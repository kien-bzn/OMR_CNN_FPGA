`timescale 1ns / 1ps

module tb_cnn_top;

    localparam WEIGHTS_DIR = "../../../weights/";

    reg        clk;
    reg        rst_n;
    reg        image_start;
    reg        pixel_valid;
    reg  [7:0] pixel_in;

    wire       busy;
    wire       result_valid;
    wire [1:0] class_out;

    reg [7:0] sample_img [0:255];
    integer i, pass_cnt;
    integer start_cycle, end_cycle, cycle_cnt;

    cnn_top #(
        .CONV_W_FILE ({WEIGHTS_DIR, "conv_weights.mem"}),
        .CONV_B_FILE ({WEIGHTS_DIR, "conv_bias.mem"}),
        .FC_W_FILE   ({WEIGHTS_DIR, "fc_weights.mem"}),
        .FC_B_FILE   ({WEIGHTS_DIR, "fc_bias.mem"}),
        .CONV_SHIFT  (5'd8)
    ) u_dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .image_start  (image_start),
        .pixel_valid  (pixel_valid),
        .pixel_in     (pixel_in),
        .busy         (busy),
        .result_valid (result_valid),
        .class_out    (class_out)
    );

    always #5 clk = ~clk;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) cycle_cnt <= 0;
        else        cycle_cnt <= cycle_cnt + 1;
    end

    task run_sample_test;
        input [1:0] expected_cls;
        begin
            for (i = 0; i < 256; i = i + 1) begin
                @(posedge clk);
                pixel_valid <= 1'b1;
                image_start <= (i == 0) ? 1'b1 : 1'b0;
                pixel_in    <= sample_img[i];
            end
            @(posedge clk);
            pixel_valid <= 1'b0;
            image_start <= 1'b0;
            start_cycle = cycle_cnt;

            wait (result_valid == 1'b1);
            end_cycle = cycle_cnt;

            if (class_out == expected_cls) begin
                pass_cnt = pass_cnt + 1;
                $display("[PASS] Sample Class %0d -> RTL class_out = %0d | Latency = %0d cycles",
                         expected_cls, class_out, (end_cycle - start_cycle));
            end else begin
                $display("[FAIL] Sample Class %0d -> RTL class_out = %0d (exp %0d) | Latency = %0d cycles",
                         expected_cls, class_out, expected_cls, (end_cycle - start_cycle));
            end

            @(posedge clk);
        end
    endtask

    initial begin
        clk = 0; rst_n = 0; image_start = 0; pixel_valid = 0; pixel_in = 0;
        pass_cnt = 0;
        #25 rst_n = 1;
        #20;

        $readmemh({WEIGHTS_DIR, "test_sample_class_0.mem"}, sample_img);
        run_sample_test(2'd0);
        #30;

        $readmemh({WEIGHTS_DIR, "test_sample_class_1.mem"}, sample_img);
        run_sample_test(2'd1);
        #30;

        $readmemh({WEIGHTS_DIR, "test_sample_class_2.mem"}, sample_img);
        run_sample_test(2'd2);
        #30;

        $readmemh({WEIGHTS_DIR, "test_sample_class_3.mem"}, sample_img);
        run_sample_test(2'd3);
        #30;

        $display("=========================================================");
        $display("Real Dataset Bit-Accurate Verification: %0d / 4 PASSED", pass_cnt);
        $display("=========================================================");
        $finish;
    end

endmodule