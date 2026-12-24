// One bipolar sample and signed weight per valid cycle.
module neuron(input logic clk, reset, valid, high_bit,
              input logic signed [7:0] weight,
              output logic signed [15:0] result,
              output logic done);
    logic [6:0] count;
    logic signed [15:0] acc;
    wire signed [15:0] extended_w = {{8{weight[7]}},weight};
    wire signed [15:0] next_acc = high_bit ? acc + extended_w : acc - extended_w;
    always_ff @(posedge clk) begin
        done <= 0;
        if (reset) begin
            count <= 0;
            acc <= 0;
            result <= 0;
        end else if (valid) begin
            count <= count + 1'b1;
            if (count == 127) begin
                result <= next_acc;
                done <= 1;
                acc <= 0;
            end else acc <= next_acc;
        end
    end
endmodule
