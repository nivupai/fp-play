// MXFP4 block dot product: the exact dot product of two blocks of 32 FP4
// (E2M1) elements, with the sum of their two UE8M0 scale exponents.
//
// An E2M1 pattern is {sign, exponent[1:0], fraction}; its magnitudes are
// 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Twice a magnitude is an integer in 0..12,
// so a product of two elements is a multiple of 1/4 with magnitude at most
// 36, and the block's dot product times four is a signed integer with
// magnitude at most 32 * 144 = 4608. Nothing is rounded.
//
// Combinational; no clock, no latency claim. Element i of a block is at
// bits [4*i+3 : 4*i]. dot_quarters and exponent are two's complement
// values on plain vectors (the timing tool's netlist reader does not
// accept signed ports).
module mxfp4_block_dot (
    input  logic [127:0] w,
    input  logic [127:0] x,
    input  logic [7:0]   w_scale,
    input  logic [7:0]   x_scale,
    output logic [13:0] dot_quarters,
    output logic [9:0]  exponent,
    output logic               is_nan
);
    // Twice the magnitude of an E2M1 pattern's low three bits.
    function automatic logic [3:0] twice_magnitude(input logic [2:0] p);
        unique case (p[2:1])
            2'd0: twice_magnitude = {3'b000, p[0]};
            2'd1: twice_magnitude = {2'b00, 1'b1, p[0]};
            2'd2: twice_magnitude = {1'b0, 1'b1, p[0], 1'b0};
            default: twice_magnitude = {1'b1, p[0], 2'b00};
        endcase
    endfunction

    // Two's complement, modulo 2^14 (the true sum is within +-4608).
    logic [13:0] sum;
    logic [7:0] product;
    logic negative;

    always_comb begin
        sum = '0;
        product = '0;
        negative = 1'b0;
        for (int i = 0; i < 32; i++) begin
            product = twice_magnitude(w[4*i +: 3]) * twice_magnitude(x[4*i +: 3]);
            negative = w[4*i + 3] ^ x[4*i + 3];
            if (negative)
                sum = sum - {6'b0, product};
            else
                sum = sum + {6'b0, product};
        end
        dot_quarters = sum;
        // (w_scale - 127) + (x_scale - 127), in -254 .. 254 for valid scales.
        exponent = 10'($signed({2'b00, w_scale}) + $signed({2'b00, x_scale}) - 10'sd254);
        is_nan = (w_scale == 8'hff) || (x_scale == 8'hff);
    end
endmodule
