// Included after Session. Every case gets an independent scheduler and KV state.
// Keep the normal session, history, graph cache and preferred prefill width intact.
bool Session::selfTest(const MobiRequestV1& r, std::string& report) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto ms = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    device.request = r.request_id;
    device.testing = true;
    std::string firstFailure;
    auto line = [&](const std::string& s) {
        report += s + "\n";
        trace("selftest " + s);
    };
    auto check = [&](bool ok, const std::string& stage, const std::string& details) {
        if (!ok && firstFailure.empty() && !device.stopped())
            firstFailure = stage;
        line("case=" + stage + (device.stopped() ? " cancelled" : ok ? " ok" : " FAIL") + details);
    };
    auto failure = [&]() {
        if (device.diagnostic.empty())
            return std::string(" step=ports_or_nonfinite");
        std::string detail = " graph=" + device.diagnostic.substr(0, device.diagnostic.find(' ')) +
                             " step=" + PcControls::stage(device.diagnostic);
        for (const char* key : {"call_ms", "unix_ms", "resident", "VmRSS_kib", "MemAvailable_kib", "CmaFree_kib"}) {
            const auto value = PcControls::field(device.diagnostic, key);
            if (!value.empty())
                detail += " " + std::string(key) + "=" + value;
        }
        return detail;
    };
    line("runtime=x90-resident-v8 activation=" + std::string(useW4A16 ? "w4a16" : "w4a8") + " decode=" + mode +
         " prefill_rows=" + std::to_string(prefillTile) + " policy=keep_until_unload");
    const std::vector<int> ids{248045, 846,   198, 144810, 10992, 248046, 198,
                               248045, 74455, 198, 248068, 271,   248069, 271};
    const auto tokens =
        tok->encode("<|im_start|>user\n你是谁？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    check(tokens == ids && tok->decode(109266) == "你好", "tokenizer",
          " prompt_tokens=" + std::to_string(tokens.size()) + " expected=14 ref_first=109266");

    // Golden greedy tokens from the matching exported W4A16 host graphs.
    const std::vector<int> baseline{109266, 6115, 103724, 332, 48, 16451, 18, 13};
    line("reference_ids=109266,6115,103724,332,48,16451,18,13");
    bool runFailed = false;
    auto test = [&](const char* name, const char* decode, int width, int count, bool verbose) {
        if (device.stopped())
            return;
        device.beginAttempt();
        device.quality.begin(useW4A16, ids, true);
        X90W4::Runner runner(device, root, width);
        std::vector<int> out;
        auto begin = Clock::now(), first = begin;
        bool ok = runner.generateTokens(ids, nullptr, count, decode, [&](int id) {
            if (out.empty())
                first = Clock::now();
            out.push_back(id);
        });
        const double elapsed = ms(first);
        const double firstMs = std::chrono::duration<double, std::milli>(first - begin).count();
        const double rate = out.size() < 2 ? 0. : 1000 * (out.size() - 1) / std::max(0.001, elapsed);
        std::string result;
        for (int id : out)
            result += (result.empty() ? "" : ",") + std::to_string(id);
        const auto& q = device.quality;
        if (verbose || q.failed) {
            report += std::string("measurements=") + name + "\n";
            report += device.evidence;
        }
        std::string detail;
        if (!ok) {
            detail += failure();
            runFailed |= device.diagnostic.find("step=OH_NNExecutor_RunSync ") != std::string::npos;
        }
        if (q.failed) {
            const size_t mismatch = device.evidence.find("quality=mismatch");
            const auto start = device.evidence.rfind("graph=", mismatch);
            detail += " first_mismatch=" +
                      PcControls::field(device.evidence.substr(start == std::string::npos ? 0 : start), "graph");
        }
        if (q.prefix && (q.embeddings != 3 || *std::min_element(q.seen, q.seen + 12) != 14)) {
            detail += " incomplete_prefix";
            ok = false;
        }
        for (char key : std::string("epdavmhf")) {
            const double time = device.familyMs[key - 'a'];
            if (time)
                detail += std::string(" hot_") + key + "_ms=" + std::to_string(time);
        }
        const auto same = std::mismatch(out.begin(), out.end(), baseline.begin(), baseline.end());
        const auto shared = same.first - out.begin();
        const bool matched = shared == count;
        check(ok && !q.failed && matched && out.size() == size_t(count), name,
              detail + " ids=" + result + " same_prefix=" + std::to_string(shared) +
                  " first_ms=" + std::to_string(firstMs) + " decode_tokens_s=" + std::to_string(rate) +
                  " loads=" + std::to_string(device.loads) + " hits=" + std::to_string(device.hits) +
                  " hot_graph_ms=" + std::to_string(device.hotMs) + " checks=" + std::to_string(device.checks) +
                  " max_error=" + std::to_string(q.worst) + " rounds=" + std::to_string(runner.rounds) +
                  " accepted=" + std::to_string(runner.matched) + "/" + std::to_string(runner.proposed));
    };
    test("block", "block", 16, 8, true);
    test("block_repeat", "block", 16, 8, false);
    test("serial", "greedy", 1, 4, true);
    test("mtp", "mtp", 16, 8, true);
    test("mtp_repeat", "mtp", 16, 8, false);
    // Verify the four-row target separately from the speculative drafts.
    // MTP keeps the same resident graph keys. Limit 1 prevents drafting.
    test("verify_prefill", "mtp", 4, 1, true);
    device.quality.begin(false, {});

    // Distinguish the FFN half, draft KV-only path and draft query path
    // without depending on the failed front graph or replaying user inputs.
    if (useW4A16 && runFailed) {
        for (const char* key : {"p0b", "mp", "ma"}) {
            if (device.stopped())
                break;
            device.beginAttempt();
            Graph graph;
            Buffers in, out;
            const auto begin = Clock::now();
            bool ok = loadGraph(root, key, graph, true);
            for (const auto& port : graph.inputs) {
                if (!ok || port.dtype != DType::F32) {
                    ok = false;
                    break;
                }
                in.emplace_back(port.elements(), 0.f);
                auto& data = in.back();
                if (port.name == "cosine" || port.name == "gate") {
                    std::fill(data.begin(), data.end(), port.name == "cosine" ? 1.f : .5f);
                } else if (port.name != "sine") {
                    for (size_t i = 0; i < data.size(); ++i)
                        data[i] = (int(i % 17) - 8) / 256.f;
                }
            }
            ok = ok && run(device, graph, in, out) && !out.empty();
            check(ok, std::string("isolated_") + key,
                  (ok ? " result=run_finite" : failure()) + " ms=" + std::to_string(ms(begin)));
        }
    }

#ifdef KIRIN_X90_PROBES
    if (useW4A16 && !device.stopped()) {
        using namespace PcControls;
        device.beginAttempt();
        const Control control{"w4a16", x90_w4a16_model, x90_w4a16_model_size, x90_w4a16_x, x90_w4a16_y,
                              256,     "projection"};
        std::string details;
        const auto status = PcControls::check(device, control, details);
        check(status == "run_ok", "linear_w4a16",
              " result=" + status + (details.find("max_row_relative_l2=") == 0 ? " " + details : ""));
    }
#endif

    // Zero queries give equal scores. The selected values have a known mean,
    // and the merge statistics are peak=0 and mass=number of unmasked keys.
    for (int rows : X90W4::kWidths) {
        if (device.stopped())
            break;
        device.beginAttempt();
        const auto begin = Clock::now();
        Graph graph;
        const auto name = "att" + std::to_string(rows);
        const int lanes = 4 * rows;
        Buffers in{Buffer(rows * 2048), Buffer(2 * 512 * 256), Buffer(2 * 512 * 256), Buffer(lanes * 512, -10000)};
        for (int h = 0; h < 2; ++h)
            for (int k = 0; k < 4; ++k)
                std::fill_n(in[2].data() + (h * 512 + k) * 256, 256, float(h + k + 1));
        for (int i = 0; i < lanes; ++i)
            std::fill_n(in[3].data() + i * 512, 1 + i % 4, 0.f);
        Buffers out;
        bool ok = loadGraph(root, name, graph, true) && run(device, graph, in, out) && out.size() == 3 &&
                  out[0].size() == size_t(rows * 2048) && out[1].size() == size_t(2 * lanes) &&
                  out[2].size() == size_t(2 * lanes);
        float error = 0;
        for (int i = 0; ok && i < 2 * lanes; ++i) {
            const int n = i % 4 + 1;
            const float mean = 1 + i / lanes + (n - 1) * .5f;
            for (int j = 0; j < 256; ++j)
                error = std::max(error, std::abs(out[0][i * 256 + j] - mean));
            error = std::max(error, std::max(std::abs(out[1][i]), std::abs(out[2][i] - n)));
        }
        check(ok && error < .02f, name,
              (ok ? " max_abs=" + std::to_string(error) : failure()) + " ms=" + std::to_string(ms(begin)));
    }
#ifdef KIRIN_X90_PREFIX
    // Bypass the transformer. Feed the saved last token to each vocabulary
    // shard and compare against the same FP16-rounded vector in the host export.
    using Ref = PcQuality::Check;
    for (int rows : {1, 4}) {
        if (!useW4A16 || device.stopped())
            break;
        const std::string family = rows == 1 ? "h" : "f";
        Buffers in{Buffer(rows * Ref::kWidth)};
        for (int i = 0; i < int(in[0].size()); ++i)
            in[0][i] = fromHalf(x90_prefix[Ref::kHeadOffset - Ref::kWidth + i % Ref::kWidth]);
        float best = -INFINITY;
        int token = -1;
        for (int shard = 0; shard < 4 && !device.stopped(); ++shard) {
            device.beginAttempt();
            const auto begin = Clock::now();
            Graph graph;
            Buffers out;
            const auto name = family + std::to_string(shard);
            bool ok = loadGraph(root, name, graph, true) && run(device, graph, in, out) && out.size() == 1 &&
                      out[0].size() == size_t(rows * Ref::kShard);
            double error = 0;
            constexpr int samples = Ref::kShard / 64;
            for (int i = 0; ok && i < rows; ++i) {
                const auto* logits = out[0].data() + i * Ref::kShard;
                const auto* top = std::max_element(logits, logits + Ref::kShard);
                if (*top > best) {
                    best = *top;
                    token = shard * Ref::kShard + int(top - logits);
                }
                Buffer sample(samples);
                for (int j = 0; j < samples; ++j)
                    sample[j] = logits[64 * j];
                const double e = Ref::distance(sample.data(), x90_prefix + Ref::kHeadOffset + samples * shard, samples);
                error = std::max(error, e);
            }
            check(ok && error < .05, "isolated_" + name,
                  (ok ? " logits_l2=" + std::to_string(error) : failure()) + " ms=" + std::to_string(ms(begin)));
        }
        check(token == 109266, "isolated_" + family + "_top",
              " token=" + std::to_string(token) + " score=" + std::to_string(best));
    }
    if (useW4A16 && !device.stopped()) {
        device.beginAttempt();
        const auto begin = Clock::now();
        Graph graph;
        Buffers in, out;
        bool ok = loadGraph(root, "vision", graph, true) && graph.inputs.size() == 4;
        if (ok) {
            for (const auto& p : graph.inputs) {
                in.emplace_back(p.elements());
                if (p.name == "patches") {
                    for (size_t i = 0; i < in.back().size(); ++i)
                        in.back()[i] = (int(i % 257) - 128) / 128.f;
                } else if ((p.name != "cosine" && p.name != "sine" && p.name != "mask") ||
                           !readFile(root + "/vision/" + p.name + ".bin", in.back())) {
                    ok = false;
                    break;
                }
            }
        }
        ok = ok && run(device, graph, in, out) && out.size() == 1 && out[0].size() == 152 * 2048;
        double error = 0;
        if (ok) {
            Buffer sample;
            for (size_t i = 0; i < out[0].size(); i += 64)
                sample.push_back(out[0][i]);
            error = Ref::distance(sample.data(), x90_prefix + Ref::kVisionOffset, sample.size());
        }
        check(ok && error < .3, "vision",
              (ok ? " sample_l2=" + std::to_string(error) : failure()) + " ms=" + std::to_string(ms(begin)));
    }
#else
    check(false, "reference", " missing_prefix_and_vision_reference");
#endif
    if (!useW4A16)
        check(false, "reference", " requires_w4a16");
    device.testing = false;
    line(std::string("status=") +
         (device.stopped()       ? "CANCELLED"
          : firstFailure.empty() ? "PASS"
                                 : "FAIL") +
         (firstFailure.empty() ? "" : " first_failure=" + firstFailure) + " total_ms=" + std::to_string(ms(start)));
    return true; // The caller must receive the full report even when a case fails.
}
