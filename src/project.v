/*
 * TinyNPU Lite - a single-lane W4A8 neural-network inference engine for Tiny Tapeout.
 *
 * Copyright (c) 2026 GraffiT1
 * SPDX-License-Identifier: Apache-2.0
 *
 * The same arithmetic as TinyNPU (4 lanes), folded into one multiply-accumulate
 * lane so that it fits two tiles: every neuron is computed on the same hardware,
 * one after the other. It trades time for area.
 *
 * - 1 MAC lane: int8 activation x int4 weight, 20-bit accumulator
 * - 16-tap weight store (circular shift register, weight-stationary)
 * - two 16-byte activation buffers (ping-pong) so layers chain on-chip
 * - hardware requantisation: 8-bit scale, shift, round, ReLU, int8 saturation
 * - argmax unit with 7-segment output, performance counters
 * - zero-skipping and a shift-in mode (sliding window: FIR / 1-D convolution)
 * - at-speed built-in self-test (LFSR stimulus, MISR signature, pass/fail pin, loop mode)
 *
 * Host interface: a byte on ui_in is taken on every toggle of uio[0];
 * uio[1] marks the byte as a command. See docs/info.md for the command set.
 */

`default_nettype none

module tt_um_graffit1_tinynpu_lite (
    input  wire [7:0] ui_in,    // Dedicated inputs
    output wire [7:0] uo_out,   // Dedicated outputs
    input  wire [7:0] uio_in,   // IOs: Input path
    output wire [7:0] uio_out,  // IOs: Output path
    output wire [7:0] uio_oe,   // IOs: Enable path (active high: 0=input, 1=output)
    input  wire       ena,      // always 1 when the design is powered, so you can ignore it
    input  wire       clk,      // clock
    input  wire       rst_n     // reset_n - low to reset
);

  // ------------------------------------------------------------------
  // Constants
  // ------------------------------------------------------------------
  // One-hot control state: every decode is a single flip-flop output.
  localparam B_IDLE     = 0;   // waiting for bytes from the host
  localparam B_RUN      = 1;   // 16 MAC steps from the source buffer
  localparam B_FLUSH    = 2;   // last product enters the accumulator
  localparam B_RQ_LOAD  = 3;   // requantise: start
  localparam B_RQ_MUL   = 4;   //   8 shift-add steps: acc * scale
  localparam B_RQ_SHIFT = 5;   //   arithmetic shift right, one bit per clock
  localparam B_RQ_ROUND = 6;   //   add the rounding bit
  localparam B_RQ_WRITE = 7;   //   ReLU, saturate, store, argmax
  localparam B_PUSH     = 8;   // push the result into the destination buffer
  localparam B_B_FILLW  = 9;   // self-test: fill the weights from the LFSR
  localparam B_B_FILLA  = 10;  // self-test: fill the activations from the LFSR
  localparam B_B_NEXT   = 11;  // self-test: end of a pass
  localparam [11:0]
    S_IDLE     = 12'd1 << B_IDLE,
    S_RUN      = 12'd1 << B_RUN,
    S_FLUSH    = 12'd1 << B_FLUSH,
    S_RQ_LOAD  = 12'd1 << B_RQ_LOAD,
    S_RQ_MUL   = 12'd1 << B_RQ_MUL,
    S_RQ_SHIFT = 12'd1 << B_RQ_SHIFT,
    S_RQ_ROUND = 12'd1 << B_RQ_ROUND,
    S_RQ_WRITE = 12'd1 << B_RQ_WRITE,
    S_PUSH     = 12'd1 << B_PUSH,
    S_B_FILLW  = 12'd1 << B_B_FILLW,
    S_B_FILLA  = 12'd1 << B_B_FILLA,
    S_B_NEXT   = 12'd1 << B_B_NEXT;

  localparam [2:0] P_NONE = 3'd0,  // no payload expected
                   P_LW   = 3'd1,  // LOAD_W: 16 bytes
                   P_LB   = 3'd2,  // LOAD_BIAS: 2 bytes
                   P_ST   = 3'd3,  // STREAM: 16 bytes
                   P_SS   = 3'd4,  // SET_SCALE: 2 bytes
                   P_SI   = 3'd5;  // SHIFT_IN: 1 byte

  localparam [15:0] LFSR_SEED   = 16'hACE1;
  localparam [15:0] LFSR_POLY   = 16'hB400;
  localparam [15:0] MISR_SEED   = 16'hFFFF;
  localparam [7:0]  BIST_SCALE  = 8'hB5;
  localparam [3:0]  BIST_SHIFT  = 4'd13;
  localparam [15:0] BIST_GOLDEN = 16'h8AAB;      // signature of one 256-pass block (test/model.py)

  // ------------------------------------------------------------------
  // Reset and host-byte synchronisers
  // ------------------------------------------------------------------
  reg [4:0] rst_sync;
  always @(posedge clk) rst_sync <= {rst_sync[3:0], rst_n};
  wire rst_a = !rst_sync[2];  // self-test registers
  wire rst_b = !rst_sync[3];  // configuration, counters of the sequencer, argmax
  wire rst_c = !rst_sync[4];  // control state

  // A byte is valid on every toggle of uio[0]. The host changes ui_in and
  // uio[1] before the toggle, so they are stable when the edge is seen here.
  reg [2:0] stb_sync;
  always @(posedge clk) stb_sync <= {stb_sync[1:0], uio_in[0]};
  wire       stb = stb_sync[2] ^ stb_sync[1];

  reg [7:0] rxd;
  reg       rxc;
  always @(posedge clk) begin
    if (stb_sync[1] ^ stb_sync[0]) begin
      rxd <= ui_in;
      rxc <= uio_in[1];
    end
  end

  // ------------------------------------------------------------------
  // State
  // ------------------------------------------------------------------
  reg [11:0] state;
  reg [2:0]  pay_mode;
  reg [3:0]  pay_idx;
  reg [1:0]  st_flags;     // STREAM: [1] accumulate, [0] store in the destination buffer
  reg [7:0]  hold;         // low byte of the 16-bit bias
  reg        relu;
  reg [3:0]  shift;
  reg [7:0]  scale;
  reg        mask;         // the result takes part in the argmax
  reg        src_sel;      // which activation buffer RUN reads
  reg        zero_skip;    // skip MAC steps whose activation is zero
  reg        run_q;
  reg        chain_rq, chain_push;
  reg [4:0]  cnt;
  reg [27:0] rq_a;
  reg        rq_rbit;
  reg [7:0]  res;          // int8 result
  reg [7:0]  am_best;
  reg [3:0]  am_idx, am_cnt;
  reg        am_valid;
  reg [3:0]  out_sel;
  reg [7:0]  out_reg;
  reg [23:0] cyc;
  reg [15:0] macs;
  reg        count_en;
  reg [15:0] lfsr, misr;
  reg        bist_active, bist_loop, bist_done, bist_pass, bist_fail;
  reg [7:0]  pass_cnt;
  reg        heartbeat;

  // Datapath registers (no reset: always written before they are used)
  reg [63:0]  wsr;         // 16 taps x 4 bits, head tap at the low end
  reg [127:0] abuf0, abuf1;
  reg [7:0]   act_q;       // activation and weight of the MAC step in flight
  reg [3:0]   w_q;
  reg         step_valid;
  reg [11:0]  prod;
  reg         prod_valid;
  reg [19:0]  acc;

  // ------------------------------------------------------------------
  // Byte decoding
  // ------------------------------------------------------------------
  wire       byte_ok = stb && state[B_IDLE];
  wire       is_cmd  = byte_ok && rxc;
  // A payload is only pending while the chip is idle (every command that
  // starts work clears pay_mode), so the state does not need to be checked.
  wire       is_pay  = stb && !rxc && (pay_mode != P_NONE);
  wire [3:0] op      = rxd[7:4];

  wire cmd_clear = is_cmd && (op == 4'h1);
  wire mac_bus   = is_pay && (pay_mode == P_ST) && st_flags[1];
  wire push_bus  = is_pay && (pay_mode == P_ST) && st_flags[0];
  wire load_w    = is_pay && (pay_mode == P_LW);
  wire load_b    = is_pay && (pay_mode == P_LB) && pay_idx[0];
  wire shift_in  = is_pay && (pay_mode == P_SI);

  wire mac_run = run_q;  // registered copy of state[B_RUN]
  wire mac_en  = mac_bus || mac_run;
  wire b_fillw = state[B_B_FILLW];
  wire b_filla = state[B_B_FILLA];
  wire acc_clr = (cmd_clear && rxd[0]) || (b_filla && (cnt == 5'd0));

  reg [3:0] pay_last;
  always @(*) begin
    case (pay_mode)
      P_LW:    pay_last = 4'd15;
      P_ST:    pay_last = 4'd15;
      P_SI:    pay_last = 4'd0;
      default: pay_last = 4'd1;
    endcase
  end

  // ------------------------------------------------------------------
  // Activation buffers
  // ------------------------------------------------------------------
  wire [7:0] src_head  = src_sel ? abuf1[7:0] : abuf0[7:0];
  wire [7:0] act       = mac_run ? src_head : rxd;
  wire       a_push    = push_bus || state[B_PUSH] || b_filla;
  wire [7:0] push_byte = push_bus ? rxd : b_filla ? lfsr[7:0] : res;

  // RUN rotates the source buffer, so it is back in place after 16 steps.
  // SHIFT_IN pushes a host byte into the *source* buffer: the oldest sample
  // drops out, which makes the buffer a 16-sample sliding window.
  always @(posedge clk) begin
    if (mac_run && !src_sel) abuf0 <= {abuf0[7:0], abuf0[127:8]};
    else if (a_push && src_sel) abuf0 <= {push_byte, abuf0[127:8]};
    else if (shift_in && !src_sel) abuf0 <= {rxd, abuf0[127:8]};

    if (mac_run && src_sel) abuf1 <= {abuf1[7:0], abuf1[127:8]};
    else if (a_push && !src_sel) abuf1 <= {push_byte, abuf1[127:8]};
    else if (shift_in && src_sel) abuf1 <= {rxd, abuf1[127:8]};
  end

  // ------------------------------------------------------------------
  // MAC lane
  // ------------------------------------------------------------------
  // Pipeline: (0) latch activation and weight, (1) multiply, (2) accumulate.
  // With zero-skipping a step whose (latched) activation is zero stops after
  // stage 0: its product would be zero, so the result is unchanged, but the
  // product register and the accumulator adder do not toggle.
  wire step_go = step_valid && !(zero_skip && (act_q == 8'd0));

  // Weight store: rotate on a MAC step, shift in on a load (one int4 per byte).
  wire [3:0] w_head = wsr[3:0];
  wire       w_sh   = mac_en || b_fillw || load_w;
  wire [3:0] w_in   = mac_en ? w_head : b_fillw ? lfsr[3:0] : rxd[3:0];
  wire signed [11:0] product = $signed(act_q) * $signed(w_q);

  always @(posedge clk) begin
    step_valid <= mac_en && !rst_c;
    prod_valid <= step_go && !rst_c;
    if (mac_en) begin
      act_q <= act;
      w_q   <= w_head;
    end
    if (w_sh) wsr <= {w_in, wsr[63:4]};
    if (step_go) prod <= product;

    if (acc_clr) acc <= 20'd0;
    else if (load_b) acc <= {{4{rxd[7]}}, rxd, hold};
    else if (prod_valid) acc <= acc + {{8{prod[11]}}, prod};
  end

  // ------------------------------------------------------------------
  // Requantisation datapath
  // ------------------------------------------------------------------
  wire        rq_mul   = state[B_RQ_MUL];
  wire        m_bit    = scale[cnt[2:0]];
  wire [27:0] add_x    = rq_mul ? {rq_a[26:0], 1'b0} : rq_a;
  wire [27:0] add_y    = (rq_mul && m_bit) ? {{8{acc[19]}}, acc} : 28'd0;
  wire        add_c    = state[B_RQ_ROUND] && rq_rbit;
  wire [27:0] add_out  = add_x + add_y + {27'd0, add_c};

  wire       sat_hi = !rq_a[27] && (|rq_a[26:7]);
  wire       sat_lo = rq_a[27] && !(&rq_a[26:7]);
  wire [7:0] sat_v  = (relu && rq_a[27]) ? 8'd0 : sat_hi ? 8'd127 : sat_lo ? 8'h80 : rq_a[7:0];

  wire am_take = mask && (!am_valid || ($signed(sat_v) > $signed(am_best)));

  function [15:0] lfsr_step(input [15:0] x);
    lfsr_step = {1'b0, x[15:1]} ^ (x[0] ? LFSR_POLY : 16'd0);
  endfunction

  wire [11:0] state_ret = bist_active ? S_B_NEXT : S_IDLE;

  // ------------------------------------------------------------------
  // Control
  // ------------------------------------------------------------------
  always @(posedge clk) begin
    if (rst_c) begin
      state       <= S_IDLE;
      pay_mode    <= P_NONE;
      pay_idx     <= 4'd0;
      st_flags    <= 2'd0;
      src_sel     <= 1'b0;
      zero_skip   <= 1'b0;
      run_q       <= 1'b0;
      chain_rq    <= 1'b0;
      chain_push  <= 1'b0;
      count_en    <= 1'b0;
      bist_active <= 1'b0;
      bist_loop   <= 1'b0;
      bist_done   <= 1'b0;
      bist_pass   <= 1'b0;
      bist_fail   <= 1'b0;
      heartbeat   <= 1'b0;
    end else begin
      case (1'b1)
        state[B_IDLE]: begin
          if (is_cmd) begin
            pay_mode <= P_NONE;
            pay_idx  <= 4'd0;
            case (op)
              4'h1: begin  // CLEAR: [0] accumulator, [1] argmax, [2] counters, [3] buffer select
                if (rxd[1]) begin
                  am_valid <= 1'b0;
                  am_cnt   <= 4'd0;
                  am_idx   <= 4'd0;
                end
                if (rxd[2]) count_en <= 1'b1;
                if (rxd[3]) src_sel <= 1'b0;
              end
              4'h2: pay_mode <= P_LW;
              4'h3: pay_mode <= P_LB;
              4'h4: begin
                pay_mode <= P_ST;
                st_flags <= rxd[1:0];
              end
              4'h5: begin  // RUN: [0] then requantise, [1] then push
                state      <= S_RUN;
                run_q      <= 1'b1;
                cnt        <= 5'd15;
                chain_rq   <= rxd[0];
                chain_push <= rxd[1];
              end
              4'h6: pay_mode <= P_SS;
              4'h7: begin  // REQUANT: [0] then push
                state      <= S_RQ_LOAD;
                chain_push <= rxd[0];
              end
              4'h8: state <= S_PUSH;      // PUSH
              4'h9: src_sel <= ~src_sel;  // SWAP
              4'hA: begin  // READ: select the byte shown on uo_out
                out_sel <= rxd[3:0];
                if (rxd[3] && (rxd[2:0] <= 3'd4)) count_en <= 1'b0;
              end
              4'hB: begin  // BIST: [0] loop until the next command
                bist_active <= 1'b1;
                bist_loop   <= rxd[0];
                bist_done   <= 1'b0;
                bist_pass   <= 1'b0;
                bist_fail   <= 1'b0;
                pass_cnt    <= 8'd0;
                lfsr        <= LFSR_SEED;
                misr        <= MISR_SEED;
                scale       <= BIST_SCALE;
                shift       <= BIST_SHIFT;
                relu        <= 1'b0;
                chain_rq    <= 1'b1;
                chain_push  <= 1'b0;
                state       <= S_B_FILLW;
                cnt         <= 5'd15;
              end
              4'hC: pay_mode <= P_SI;
              4'hD: mask <= rxd[0];       // SET_MASK
              4'hE: zero_skip <= rxd[0];  // CONFIG
              default: ;
            endcase
          end else if (is_pay) begin
            pay_idx <= pay_idx + 4'd1;
            if (pay_idx == pay_last) pay_mode <= P_NONE;
            if (pay_mode == P_LB && !pay_idx[0]) hold <= rxd;
            if (pay_mode == P_SS) begin
              if (!pay_idx[0]) begin
                relu  <= rxd[7];
                shift <= rxd[3:0];
              end else begin
                scale <= rxd;
              end
            end
          end
        end

        state[B_RUN]: begin
          cnt <= cnt - 5'd1;
          if (cnt == 5'd0) begin
            state <= S_FLUSH;
            run_q <= 1'b0;
            cnt   <= 5'd1;
          end
        end

        state[B_FLUSH]: begin  // two clocks: the last step leaves the MAC pipeline
          cnt <= cnt - 5'd1;
          if (cnt == 5'd0) begin
            heartbeat <= ~heartbeat;
            state     <= chain_rq ? S_RQ_LOAD : state_ret;
          end
        end

        state[B_RQ_LOAD]: begin
          rq_a  <= 28'd0;
          cnt   <= 5'd7;
          state <= S_RQ_MUL;
          if (bist_active) misr <= lfsr_step(misr) ^ acc[15:0] ^ {12'd0, acc[19:16]};
        end

        state[B_RQ_MUL]: begin
          rq_a <= add_out;
          if (cnt == 5'd0) begin
            cnt     <= {1'b0, shift};
            rq_rbit <= 1'b0;
            state   <= S_RQ_SHIFT;
          end else begin
            cnt <= cnt - 5'd1;
          end
        end

        state[B_RQ_SHIFT]: begin
          if (cnt == 5'd0) begin
            state <= S_RQ_ROUND;
          end else begin
            rq_a    <= {rq_a[27], rq_a[27:1]};
            rq_rbit <= rq_a[0];
            cnt     <= cnt - 5'd1;
          end
        end

        state[B_RQ_ROUND]: begin
          rq_a  <= add_out;
          state <= S_RQ_WRITE;
        end

        state[B_RQ_WRITE]: begin
          res <= sat_v;
          if (mask) am_cnt <= am_cnt + 4'd1;
          if (am_take) begin
            am_best  <= sat_v;
            am_idx   <= am_cnt;
            am_valid <= 1'b1;
          end
          if (bist_active) misr <= lfsr_step(misr) ^ {8'd0, sat_v};
          state <= chain_push ? S_PUSH : state_ret;
        end

        state[B_PUSH]: state <= state_ret;

        state[B_B_FILLW]: begin
          lfsr <= lfsr_step(lfsr);
          cnt  <= cnt - 5'd1;
          if (cnt == 5'd0) begin
            state <= S_B_FILLA;
            cnt   <= 5'd15;
          end
        end

        state[B_B_FILLA]: begin
          lfsr <= lfsr_step(lfsr);
          cnt  <= cnt - 5'd1;
          if (cnt == 5'd0) begin
            src_sel <= ~src_sel;
            state   <= S_RUN;
            run_q   <= 1'b1;
            cnt     <= 5'd15;
          end
        end

        state[B_B_NEXT]: begin
          pass_cnt <= pass_cnt + 8'd1;
          relu     <= ~relu;
          cnt      <= 5'd15;
          state    <= S_B_FILLW;
          if (pass_cnt == 8'd255) begin
            bist_done <= 1'b1;
            bist_pass <= (misr == BIST_GOLDEN);
            if (misr != BIST_GOLDEN) bist_fail <= 1'b1;
            lfsr <= LFSR_SEED;
            misr <= MISR_SEED;
            if (!bist_loop) begin
              bist_active <= 1'b0;
              state       <= S_IDLE;
            end
          end
        end

        default: state <= S_IDLE;
      endcase

      // Any command byte ends a running self-test.
      if (stb && rxc && bist_active) begin
        bist_active <= 1'b0;
        pay_mode    <= P_NONE;
        state       <= S_IDLE;
        run_q       <= 1'b0;
      end
    end

    // Earlier reset stages (the state machine is still held in reset by rst_c).
    if (rst_b) begin
      relu     <= 1'b0;
      shift    <= 4'd0;
      mask     <= 1'b1;
      res      <= 8'd0;
      am_idx   <= 4'd0;
      am_cnt   <= 4'd0;
      am_valid <= 1'b0;
      out_sel  <= 4'd15;
      cnt      <= 5'd0;
    end
    if (rst_a) begin
      lfsr     <= LFSR_SEED;
      misr     <= MISR_SEED;
      pass_cnt <= 8'd0;
    end
  end

  // ------------------------------------------------------------------
  // Performance counters: clocks and executed (not skipped) MAC steps since
  // CLEAR[2], frozen by READ 8..12
  // ------------------------------------------------------------------
  always @(posedge clk) begin
    if (cmd_clear && rxd[2]) begin
      cyc  <= 24'd0;
      macs <= 16'd0;
    end else if (count_en) begin
      cyc <= cyc + 24'd1;
      if (step_go) macs <= macs + 16'd1;
    end
  end

  // ------------------------------------------------------------------
  // Output byte
  // ------------------------------------------------------------------
  reg [6:0] seg;
  always @(*) begin
    case (am_idx)
      4'h0: seg = 7'h3F;
      4'h1: seg = 7'h06;
      4'h2: seg = 7'h5B;
      4'h3: seg = 7'h4F;
      4'h4: seg = 7'h66;
      4'h5: seg = 7'h6D;
      4'h6: seg = 7'h7D;
      4'h7: seg = 7'h07;
      4'h8: seg = 7'h7F;
      4'h9: seg = 7'h6F;
      4'hA: seg = 7'h77;
      4'hB: seg = 7'h7C;
      4'hC: seg = 7'h39;
      4'hD: seg = 7'h5E;
      4'hE: seg = 7'h79;
      default: seg = 7'h71;
    endcase
  end

  wire busy = !state[B_IDLE];

  always @(posedge clk) begin
    case (out_sel)
      4'd0:  out_reg <= res;
      4'd4:  out_reg <= {4'd0, am_idx};
      4'd5:  out_reg <= am_best;
      4'd6:  out_reg <= misr[7:0];
      4'd7:  out_reg <= misr[15:8];
      4'd8:  out_reg <= cyc[7:0];
      4'd9:  out_reg <= cyc[15:8];
      4'd10: out_reg <= cyc[23:16];
      4'd11: out_reg <= macs[7:0];
      4'd12: out_reg <= macs[15:8];
      4'd13: out_reg <= {bist_done, bist_pass, bist_fail, am_valid, src_sel, relu, zero_skip, mask};
      4'd14: out_reg <= 8'h4C;  // chip ID 'L'
      4'd15: out_reg <= {1'b0, am_valid ? seg : 7'h40};  // recognised class on the 7-segment display
      default: out_reg <= 8'd0;
    endcase
  end

  assign uo_out  = out_reg;
  assign uio_out = {heartbeat, bist_pass, bist_done, busy, 4'b0000};
  assign uio_oe  = 8'b1111_0000;

  // List all unused inputs to prevent warnings
  wire _unused = &{ena, uio_in[7:2], 1'b0};

endmodule
