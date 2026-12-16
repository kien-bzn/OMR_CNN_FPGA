	component uart_sys is
		port (
			clk_clk       : in  std_logic                    := 'X';             -- clk
			reset_reset_n : in  std_logic                    := 'X';             -- reset_n
			uart_ext_RXD  : in  std_logic                    := 'X';             -- RXD
			uart_ext_TXD  : out std_logic;                                       -- TXD
			uart_rx_ready : in  std_logic                    := 'X';             -- ready
			uart_rx_data  : out std_logic_vector(7 downto 0);                    -- data
			uart_rx_error : out std_logic;                                       -- error
			uart_rx_valid : out std_logic;                                       -- valid
			uart_tx_data  : in  std_logic_vector(7 downto 0) := (others => 'X'); -- data
			uart_tx_error : in  std_logic                    := 'X';             -- error
			uart_tx_valid : in  std_logic                    := 'X';             -- valid
			uart_tx_ready : out std_logic                                        -- ready
		);
	end component uart_sys;

	u0 : component uart_sys
		port map (
			clk_clk       => CONNECTED_TO_clk_clk,       --      clk.clk
			reset_reset_n => CONNECTED_TO_reset_reset_n, --    reset.reset_n
			uart_ext_RXD  => CONNECTED_TO_uart_ext_RXD,  -- uart_ext.RXD
			uart_ext_TXD  => CONNECTED_TO_uart_ext_TXD,  --         .TXD
			uart_rx_ready => CONNECTED_TO_uart_rx_ready, --  uart_rx.ready
			uart_rx_data  => CONNECTED_TO_uart_rx_data,  --         .data
			uart_rx_error => CONNECTED_TO_uart_rx_error, --         .error
			uart_rx_valid => CONNECTED_TO_uart_rx_valid, --         .valid
			uart_tx_data  => CONNECTED_TO_uart_tx_data,  --  uart_tx.data
			uart_tx_error => CONNECTED_TO_uart_tx_error, --         .error
			uart_tx_valid => CONNECTED_TO_uart_tx_valid, --         .valid
			uart_tx_ready => CONNECTED_TO_uart_tx_ready  --         .ready
		);

