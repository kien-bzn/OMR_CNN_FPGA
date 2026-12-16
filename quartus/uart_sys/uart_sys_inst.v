	uart_sys u0 (
		.clk_clk       (<connected-to-clk_clk>),       //      clk.clk
		.reset_reset_n (<connected-to-reset_reset_n>), //    reset.reset_n
		.uart_ext_RXD  (<connected-to-uart_ext_RXD>),  // uart_ext.RXD
		.uart_ext_TXD  (<connected-to-uart_ext_TXD>),  //         .TXD
		.uart_rx_ready (<connected-to-uart_rx_ready>), //  uart_rx.ready
		.uart_rx_data  (<connected-to-uart_rx_data>),  //         .data
		.uart_rx_error (<connected-to-uart_rx_error>), //         .error
		.uart_rx_valid (<connected-to-uart_rx_valid>), //         .valid
		.uart_tx_data  (<connected-to-uart_tx_data>),  //  uart_tx.data
		.uart_tx_error (<connected-to-uart_tx_error>), //         .error
		.uart_tx_valid (<connected-to-uart_tx_valid>), //         .valid
		.uart_tx_ready (<connected-to-uart_tx_ready>)  //         .ready
	);

