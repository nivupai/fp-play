// Fixed-point accumulation of one MXFP4 block dot product.
//
// The term is dot_quarters * 2^(exponent - 2). The accumulator is a signed
// 48-bit two's complement integer whose least significant bit weighs
// 2^-24. The term's magnitude is shifted onto that grid:
//
//   shift = exponent - 2 + 24
//   shift >= 0: left shift; overflow if the result needs 48 bits or more
//   shift <  0: right shift; the bits shifted out are dropped (toward
//               zero) and reported as inexact
//
// and added with its sign. A sum outside the signed 48-bit range is an
// overflow; acc_out then holds the low 48 bits.
//
// Combinational; no clock, no register, no latency claim. Ports are plain
// vectors holding two's complement values.
module mxfp4_accumulate (
    input  logic [47:0] acc_in,
    input  logic [13:0] dot_quarters,
    input  logic [9:0]  exponent,
    output logic [47:0] acc_out,
    output logic               overflow,
    output logic               inexact
);
    logic [12:0] magnitude;
    // Two's complement values on plain vectors.
    logic [10:0] shift;
    logic [60:0] wide;
    logic [46:0] term;
    logic [12:0] dropped;
    logic term_overflow;
    logic [48:0] signed_term;
    logic [48:0] sum;

    always_comb begin
        magnitude = dot_quarters[13] ? 13'(-dot_quarters) : 13'(dot_quarters);
        shift = {exponent[9], exponent} + 11'd22;
        wide = '0;
        term = '0;
        dropped = '0;
        term_overflow = 1'b0;
        inexact = 1'b0;
        if ($signed(shift) >= 11'sd48) begin
            term_overflow = (magnitude != 13'd0);
        end else if (!shift[10]) begin
            wide = {48'b0, magnitude} << shift[5:0];
            term = wide[46:0];
            term_overflow = (wide[60:47] != 14'd0);
        end else if ($signed(shift) <= -11'sd13) begin
            inexact = (magnitude != 13'd0);
        end else begin
            // Right shift by 1 .. 12.
            term = {34'b0, magnitude >> 4'(-shift)};
            dropped = magnitude & ((13'd1 << 4'(-shift)) - 13'd1);
            inexact = (dropped != 13'd0);
        end
        signed_term = dot_quarters[13] ? -{2'b00, term} : {2'b00, term};
        sum = {acc_in[47], acc_in} + signed_term;
        acc_out = sum[47:0];
        overflow = term_overflow || (sum[48] != sum[47]);
    end
endmodule
