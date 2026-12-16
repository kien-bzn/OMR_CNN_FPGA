# Primary 50 MHz onboard oscillator clock (20.0 ns period)
create_clock -name clk -period 20.000 [get_ports {clk}]

# Automatically calculate internal clock skew and jitter
derive_pll_clocks
derive_clock_uncertainty

# Exclude asynchronous reset, slow 115200-baud UART pins, and LEDs from setup/hold checks
set_false_path -from [get_ports {rst_n uart_rx_pin}]
set_false_path -to [get_ports {uart_tx_pin led_class[*] led_busy}]