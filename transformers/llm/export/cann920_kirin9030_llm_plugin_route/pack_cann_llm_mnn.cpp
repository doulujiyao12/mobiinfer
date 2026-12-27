//
//  pack_cann_llm_mnn.cpp
//  Splices pre_mrope.mnn + K x OpType_Plugin("CANN") chunks (from all_chunks_manifest.json)
//  + post_lm_head.mnn into a complete end-to-end Qwen3-VL-2B `llm.mnn` FlatBuffer!
//

#ifndef FLATBUFFERS_LOCALE_INDEPENDENT
#define FLATBUFFERS_LOCALE_INDEPENDENT 0
#endif

#include "MNN_generated.h"
#include "flatbuffers/flexbuffers.h"
#include "rapidjson/document.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::unique_ptr<MNN::NetT> loadNetT(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.good()) {
        std::fprintf(stderr, "[ERROR] Failed to open MNN file: %s\n", path.c_str());
        return nullptr;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        return nullptr;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz).good()) {
        return nullptr;
    }
    return MNN::UnPackNet(buf.data());
}

bool saveNetT(const MNN::NetT& net, const std::string& path) {
    flatbuffers::FlatBufferBuilder fbb(1024 * 1024);
    auto offset = MNN::Net::Pack(fbb, &net);
    MNN::FinishNetBuffer(fbb, offset);
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.good()) {
        std::fprintf(stderr, "[ERROR] Failed to write MNN file: %s\n", path.c_str());
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
              static_cast<std::streamsize>(fbb.GetSize()));
    return ofs.good();
}

int findTensorIndex(const MNN::NetT& net, const std::string& name) {
    for (size_t i = 0; i < net.tensorName.size(); ++i) {
        if (net.tensorName[i] == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

std::unique_ptr<MNN::AttributeT> makeStringAttr(const std::string& key, const std::string& val) {
    std::unique_ptr<MNN::AttributeT> attr(new MNN::AttributeT());
    attr->key = key;
    attr->s   = val;
    return attr;
}

std::unique_ptr<MNN::AttributeT> makeStringListAttr(const std::string& key, const std::vector<std::string>& vals) {
    std::unique_ptr<MNN::AttributeT> attr(new MNN::AttributeT());
    attr->key = key;
    attr->list.reset(new MNN::ListValueT());
    attr->list->s = vals;
    return attr;
}

std::unique_ptr<MNN::AttributeT> makeIntListAttr(const std::string& key, const std::vector<int32_t>& vals) {
    std::unique_ptr<MNN::AttributeT> attr(new MNN::AttributeT());
    attr->key = key;
    attr->list.reset(new MNN::ListValueT());
    attr->list->i = vals;
    return attr;
}

std::unique_ptr<MNN::AttributeT> makeOutputSpecAttr(const std::string& key, const std::vector<int32_t>& dims) {
    std::unique_ptr<MNN::AttributeT> attr(new MNN::AttributeT());
    attr->key = key;
    attr->tensor.reset(new MNN::BlobT());
    attr->tensor->dataFormat = MNN::MNN_DATA_FORMAT_NCHW;
    attr->tensor->dataType   = MNN::DataType_DT_FLOAT;
    attr->tensor->dims       = dims;
    return attr;
}

std::unique_ptr<MNN::AttributeT> makeStateAttr(int stateNum,
                                               int maxLength,
                                               int axis,
                                               const std::string& dtype,
                                               const std::vector<std::vector<int32_t>>& shapes) {
    flexbuffers::Builder fb;
    fb.Map([&]() {
        fb.Int("number", stateNum);
        fb.Int("max_length", maxLength);
        fb.Int("axis", axis);
        fb.String("dtype", dtype);
        fb.Vector("shape", [&]() {
            for (const auto& s : shapes) {
                fb.Vector([&]() {
                    for (int32_t d : s) {
                        fb.Int(d);
                    }
                });
            }
        });
    });
    fb.Finish();

    std::unique_ptr<MNN::AttributeT> attr(new MNN::AttributeT());
    attr->key = "state";
    attr->tensor.reset(new MNN::BlobT());
    attr->tensor->dataFormat = MNN::MNN_DATA_FORMAT_NCHW;
    attr->tensor->dataType   = MNN::DataType_DT_UINT8;
    attr->tensor->uint8s     = fb.GetBuffer();
    return attr;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <pre_mrope.mnn> <post_lm_head.mnn> <all_chunks_manifest.json> <out_llm.mnn> [omc_subdir_prefix]\n",
                     argv[0]);
        return 2;
    }
    const std::string prePath      = argv[1];
    const std::string postPath     = argv[2];
    const std::string manifestPath = argv[3];
    const std::string outPath      = argv[4];
    const std::string omcPrefix    = (argc >= 6) ? argv[5] : "";

    auto preNet  = loadNetT(prePath);
    auto postNet = loadNetT(postPath);
    if (!preNet || !postNet) {
        return 1;
    }

    // Parse all_chunks_manifest.json
    std::ifstream mfs(manifestPath);
    if (!mfs.good()) {
        std::fprintf(stderr, "[ERROR] Failed to open manifest: %s\n", manifestPath.c_str());
        return 1;
    }
    std::ostringstream oss;
    oss << mfs.rdbuf();
    rapidjson::Document doc;
    doc.Parse(oss.str().c_str());
    if (doc.HasParseError() || !doc.IsObject() || !doc.HasMember("chunks") || !doc["chunks"].IsArray()) {
        std::fprintf(stderr, "[ERROR] Invalid manifest JSON: %s\n", manifestPath.c_str());
        return 1;
    }

    // Start merged net from preNet
    MNN::NetT merged;
    merged.bizCode         = "MNN_CANN_LLM";
    merged.sourceType      = preNet->sourceType;
    merged.extraInfo       = std::move(preNet->extraInfo);
    merged.usage           = preNet->usage;
    merged.mnn_uuid        = preNet->mnn_uuid;
    merged.tensorName      = preNet->tensorName;
    merged.oplists         = std::move(preNet->oplists);
    merged.extraTensorDescribe = std::move(preNet->extraTensorDescribe);

    // Look up key tensors produced by pre_mrope.mnn
    const int idxHIn     = findTensorIndex(merged, "h_in");
    const int idxCos     = findTensorIndex(merged, "rotary_cos");
    const int idxSin     = findTensorIndex(merged, "rotary_sin");
    const int idxMask    = findTensorIndex(merged, "local_mask");
    const int idxDs0     = findTensorIndex(merged, "deepstack_0");
    const int idxDs1     = findTensorIndex(merged, "deepstack_1");
    const int idxDs2     = findTensorIndex(merged, "deepstack_2");
    if (idxHIn < 0 || idxCos < 0 || idxSin < 0 || idxMask < 0 || idxDs0 < 0 || idxDs1 < 0 || idxDs2 < 0) {
        std::fprintf(stderr, "[ERROR] Missing expected pre_mrope outputs (h_in=%d cos=%d sin=%d mask=%d ds=%d,%d,%d)\n",
                     idxHIn, idxCos, idxSin, idxMask, idxDs0, idxDs1, idxDs2);
        return 1;
    }

    int curHiddenIdx = idxHIn;
    const auto& chunks = doc["chunks"].GetArray();
    for (rapidjson::SizeType ci = 0; ci < chunks.Size(); ++ci) {
        const auto& c = chunks[ci];
        const int startLayer = c["start_layer"].GetInt();
        const int endLayer   = c["end_layer"].GetInt();

        std::vector<int32_t> seqLens;
        for (const auto& v : c["seq_len"].GetArray()) {
            seqLens.push_back(v.GetInt());
        }
        std::vector<std::string> extInputs;
        for (const auto& v : c["inputs"].GetArray()) {
            extInputs.push_back(v.GetString());
        }
        std::vector<std::string> extOutputs;
        for (const auto& v : c["outputs"].GetArray()) {
            extOutputs.push_back(v.GetString());
        }
        std::vector<int32_t> allInputShape;
        for (const auto& v : c["allInputShape"].GetArray()) {
            allInputShape.push_back(v.GetInt());
        }
        std::vector<std::string> gearOmcPaths;
        const char* omcKey = c.HasMember("flat_gear_omc_paths") ? "flat_gear_omc_paths" : "gear_omc_paths";
        for (const auto& v : c[omcKey].GetArray()) {
            std::string rel = v.GetString();
            if (!omcPrefix.empty()) {
                rel = omcPrefix + "/" + rel;
            }
            gearOmcPaths.push_back(rel);
        }

        // Map chunk external inputs to graph tensor indices
        std::vector<int32_t> opInIdx;
        for (const auto& inName : extInputs) {
            if (inName == "hidden_states") {
                opInIdx.push_back(curHiddenIdx);
            } else if (inName == "rotary_cos") {
                opInIdx.push_back(idxCos);
            } else if (inName == "rotary_sin") {
                opInIdx.push_back(idxSin);
            } else if (inName == "local_mask") {
                opInIdx.push_back(idxMask);
            } else if (inName == "deepstack_0") {
                opInIdx.push_back(idxDs0);
            } else if (inName == "deepstack_1") {
                opInIdx.push_back(idxDs1);
            } else if (inName == "deepstack_2") {
                opInIdx.push_back(idxDs2);
            } else {
                std::fprintf(stderr, "[ERROR] Unknown chunk external input '%s'\n", inName.c_str());
                return 1;
            }
        }

        // Allocate output tensor index for this chunk
        const int outIdx = static_cast<int>(merged.tensorName.size());
        merged.tensorName.push_back("cann_chunk_" + std::to_string(ci) + "_hidden_out");

        // Build OpType_Plugin("CANN")
        std::unique_ptr<MNN::OpT> op(new MNN::OpT());
        op->name = "cann_llm_chunk_" + std::to_string(ci) + "_layers_" + std::to_string(startLayer) + "_" +
                   std::to_string(endLayer);
        op->type          = MNN::OpType_Plugin;
        op->inputIndexes  = opInIdx;
        op->outputIndexes = {outIdx};
        op->main.type     = MNN::OpParameter_Plugin;

        auto* plugin  = new MNN::PluginT();
        plugin->type  = "CANN";
        plugin->attr.push_back(makeStringListAttr("gear_omc_paths", gearOmcPaths));
        plugin->attr.push_back(makeIntListAttr("seq_len", seqLens));
        plugin->attr.push_back(makeStringListAttr("inputs", extInputs));
        plugin->attr.push_back(makeStringListAttr("outputs", extOutputs));
        plugin->attr.push_back(makeIntListAttr("allInputShape", allInputShape));
        plugin->attr.push_back(makeStringAttr("kv_dtype", "fp16"));

        const auto& gearOutputs = c["gear_outputs"];
        for (size_t gi = 0; gi < seqLens.size(); ++gi) {
            const std::string oKey = "o_" + std::to_string(gi) + "_0";
            std::vector<int32_t> oDims;
            for (const auto& d : gearOutputs[oKey.c_str()]["dims"].GetArray()) {
                oDims.push_back(d.GetInt());
            }
            plugin->attr.push_back(makeOutputSpecAttr(oKey, oDims));
        }

        const auto& st      = c["state"];
        const int stNum     = st["number"].GetInt();
        const int stMaxLen  = st["max_length"].GetInt();
        const int stAxis    = st["axis"].GetInt();
        std::vector<std::vector<int32_t>> stShapes;
        for (const auto& sv : st["shape"].GetArray()) {
            std::vector<int32_t> dims;
            for (const auto& d : sv.GetArray()) {
                dims.push_back(d.GetInt());
            }
            stShapes.push_back(std::move(dims));
        }
        plugin->attr.push_back(makeStateAttr(stNum, stMaxLen, stAxis, "fp16", stShapes));

        op->main.value = plugin;
        merged.oplists.push_back(std::move(op));
        curHiddenIdx = outIdx;

        std::printf("[PACK] Added chunk %u layers [%d, %d): in=%zu omcs=%zu -> tensor %d\n",
                    ci, startLayer, endLayer, opInIdx.size(), gearOmcPaths.size(), curHiddenIdx);
    }

    // Splice post_lm_head.mnn onto curHiddenIdx
    const int postHiddenInIdx = findTensorIndex(*postNet, "hidden_states_in");
    if (postHiddenInIdx < 0) {
        std::fprintf(stderr, "[ERROR] post_lm_head.mnn missing 'hidden_states_in'\n");
        return 1;
    }

    std::set<std::string> existingNames(merged.tensorName.begin(), merged.tensorName.end());
    std::vector<int> postToMerged(postNet->tensorName.size(), -1);
    for (size_t i = 0; i < postNet->tensorName.size(); ++i) {
        if (static_cast<int>(i) == postHiddenInIdx) {
            postToMerged[i] = curHiddenIdx;
            continue;
        }
        std::string name = postNet->tensorName[i];
        if (name != "logits_index" && name != "logits" && name != "hidden_states" && existingNames.count(name)) {
            name = "post/" + name;
        }
        postToMerged[i] = static_cast<int>(merged.tensorName.size());
        merged.tensorName.push_back(name);
        existingNames.insert(name);
    }

    for (auto& op : postNet->oplists) {
        if (op->type == MNN::OpType_Input && op->outputIndexes.size() == 1 &&
            op->outputIndexes[0] == postHiddenInIdx) {
            continue; // Replaced by last CANN chunk output!
        }
        for (int& idx : op->inputIndexes) {
            idx = postToMerged[idx];
        }
        for (int& idx : op->outputIndexes) {
            idx = postToMerged[idx];
        }
        merged.oplists.push_back(std::move(op));
    }

    for (auto& desc : postNet->extraTensorDescribe) {
        if (desc->index == postHiddenInIdx) {
            continue;
        }
        desc->index = postToMerged[desc->index];
        merged.extraTensorDescribe.push_back(std::move(desc));
    }

    merged.outputName   = {"logits", "hidden_states"};
    merged.tensorNumber = static_cast<int>(merged.tensorName.size());

    if (!saveNetT(merged, outPath)) {
        return 1;
    }
    std::printf("[DONE] Packed full 28-layer CANN LLM graph -> %s (ops=%zu, tensors=%zu)\n",
                outPath.c_str(), merged.oplists.size(), merged.tensorName.size());
    return 0;
}
