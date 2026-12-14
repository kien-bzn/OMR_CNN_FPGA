`timescale 1ns / 1ps

module tb_fc_argmax;

    reg        clk;
    reg        rst_n;
    reg        start;
    wire       done;
    wire [1:0] class_out;
    wire [7:0] feat_rd_addr;
    wire [7:0] feat_rd_data;

    integer i, fd;

    // Mock 196-byte feature memory (every element = 10)
    reg [7:0] mock_feat [0:195];
    assign feat_rd_data = mock_feat[feat_rd_addr];

    initial begin
        for (i = 0; i < 196; i = i + 1)
            mock_feat[i] = 8'd10;

        // Generate temporary FC .mem files
        fd = $fopen("test_fc_w.mem", "w");
        for (i = 0; i < 196; i = i + 1) $fdisplay(fd, "FF"); // Class 0: -1
        for (i = 0; i < 196; i = i + 1) $fdisplay(fd, "01"); // Class 1: +1
        for (i = 0; i < 196; i = i + 1) $fdisplay(fd, "02"); // Class 2: +2
        for (i = 0; i < 196; i = i + 1) $fdisplay(fd, "00"); // Class 3:  0
        $fclose(fd);

        fd = $fopen("test_fc_b.mem", "w");
        $fdisplay(fd, "00"); // Class 0 bias:   0 -> logit = -1960
        $fdisplay(fd, "05"); // Class 1 bias:  +5 -> logit = +1965
        $fdisplay(fd, "F6"); // Class 2 bias: -10 -> logit = +3910 (WINNER)
        $fdisplay(fd, "32"); // Class 3 bias: +50 -> logit =   +50
        $fclose(fd);
    end

    fc_argmax #(
        .FC_W_FILE ("test_fc_w.mem"),
        .FC_B_FILE ("test_fc_b.mem")
    ) u_fc (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (start),
        .done         (done),
        .class_out    (class_out),
        .feat_rd_addr (feat_rd_addr),
        .feat_rd_data (feat_rd_data)
    );

    always #5 clk = ~clk;

    initial begin
        clk = 0; rst_n = 0; start = 0;
        #25 rst_n = 1;

        @(posedge clk);
        start <= 1'b1;
        @(posedge clk);
        start <= 1'b0;

        wait (done == 1'b1);
        @(posedge clk);
        $display("[FC Argmax] class_out = %0d (exp 2) | best_score = %0d (exp 3910)",
                 class_out, u_fc.best_score);

        #20 $finish;
    end

endmodule