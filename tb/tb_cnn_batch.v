`timescale 1ns / 1ps

module tb_cnn_batch;

    localparam WEIGHTS_DIR   = "../../../weights/";
    localparam MANIFEST_FILE = "../../../weights/manifest.txt";
    localparam RTL_CSV_FILE  = "../../../weights/rtl_test_results.csv";
    localparam HEX_BASE_DIR  = "../../../test/";

    reg        clk;
    reg        rst_n;
    reg        image_start;
    reg        pixel_valid;
    reg  [7:0] pixel_in;

    wire       busy;
    wire       result_valid;
    wire [1:0] class_out;

    reg [7:0] sample_img [0:255];

    integer fd_in, fd_out, status;
    integer gt_cls, py_pred;
    reg [8*64-1:0] rel_path;

    integer i, total_imgs, match_py_cnt, correct_gt_cnt;
    integer cm [0:3][0:3];
    integer r, c;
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

    initial begin
        clk = 0; rst_n = 0; image_start = 0; pixel_valid = 0; pixel_in = 0;
        total_imgs = 0; match_py_cnt = 0; correct_gt_cnt = 0;
        for (r = 0; r < 4; r = r + 1)
            for (c = 0; c < 4; c = c + 1)
                cm[r][c] = 0;

        #25 rst_n = 1;
        #20;

        fd_in = $fopen(MANIFEST_FILE, "r");
        if (fd_in == 0) begin
            $display("ERROR: Cannot open %s", MANIFEST_FILE);
            $finish;
        end

        fd_out = $fopen(RTL_CSV_FILE, "w");
        $fdisplay(fd_out, "stt,gt_class,py_pred,rtl_pred,bit_exact_match,latency_cycles");

        while (!$feof(fd_in)) begin
            rel_path = 0;
            status = $fscanf(fd_in, "%d %d %s\n", gt_cls, py_pred, rel_path);
            if (status == 3) begin
                $readmemh({HEX_BASE_DIR, rel_path}, sample_img);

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

                total_imgs = total_imgs + 1;
                if (class_out == py_pred[1:0]) match_py_cnt = match_py_cnt + 1;
                if (class_out == gt_cls[1:0])  correct_gt_cnt = correct_gt_cnt + 1;
                cm[gt_cls][class_out] = cm[gt_cls][class_out] + 1;

                $fdisplay(fd_out, "%0d,%0d,%0d,%0d,%0d,%0d",
                          total_imgs, gt_cls, py_pred, class_out,
                          (class_out == py_pred[1:0]), (end_cycle - start_cycle));

                if (class_out != py_pred[1:0]) begin
                    $display("[MISMATCH] #%0d (%0s): GT=%0d | Py=%0d | RTL=%0d",
                             total_imgs, rel_path, gt_cls, py_pred, class_out);
                end

                @(posedge clk);
            end
        end

        $fclose(fd_in);
        $fclose(fd_out);

        $display("=========================================================");
        $display("Total Test Images Evaluated : %0d", total_imgs);
        $display("Bit-Exact Parity (RTL == Py): %0d / %0d (%.2f%%)",
                 match_py_cnt, total_imgs, (100.0 * match_py_cnt) / total_imgs);
        $display("RTL Classification Accuracy : %0d / %0d (%.2f%%)",
                 correct_gt_cnt, total_imgs, (100.0 * correct_gt_cnt) / total_imgs);
        $display("---------------------------------------------------------");
        $display("RTL 4x4 Confusion Matrix (Rows=GT 0..3, Cols=Pred 0..3):");
        for (r = 0; r < 4; r = r + 1) begin
            $display("  GT %0d : %4d  %4d  %4d  %4d",
                     r, cm[r][0], cm[r][1], cm[r][2], cm[r][3]);
        end
        $display("=========================================================");
        $finish;
    end

endmodule