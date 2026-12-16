
module uart_sys (
	clk_clk,
	reset_reset_n,
	uart_ext_RXD,
	uart_ext_TXD,
	uart_rx_ready,
	uart_rx_data,
	uart_rx_error,
	uart_rx_valid,
	uart_tx_data,
	uart_tx_error,
	uart_tx_valid,
	uart_tx_ready);	

	input		clk_clk;
	input		reset_reset_n;
	input		uart_ext_RXD;
	output		uart_ext_TXD;
	input		uart_rx_ready;
	output	[7:0]	uart_rx_data;
	output		uart_rx_error;
	output		uart_rx_valid;
	input	[7:0]	uart_tx_data;
	input		uart_tx_error;
	input		uart_tx_valid;
	output		uart_tx_ready;
endmodule
