module replay;
    logic clk=0, reset=1, valid=0, high_bit;
    logic signed [7:0] weight;
    wire signed [15:0] result;
    wire done;
    neuron dut(.*);
    always #5 clk = ~clk;
    integer fd, a, b, expected, i;
    initial begin
        fd=$fopen("build/vectors.txt","r");
        if (!fd) $fatal(1,"Missing vectors");
        @(negedge clk);
        reset=0;
        for(i=0;i<40960;i=i+1) begin
            if(i%17==0) begin
                valid=0;
                @(negedge clk);
                if(done) $fatal(1,"Spurious output");
            end
            if($fscanf(fd,"%d %d %d",a,b,expected)!=3) $fatal(1,"Bad vector");
            high_bit=(a==1);
            weight=b;
            valid=1;
            @(negedge clk);
            if(done !== (i%128==127)) $fatal(1,"Timing at %d",i);
            if(done && $signed(result) !== expected) $fatal(1,"Mismatch at %d",i);
        end
        $display("RTL passed 320 neuron outputs including stalls");
        $finish;
    end
endmodule
