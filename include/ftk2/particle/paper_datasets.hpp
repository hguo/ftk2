#pragma once
/**
 * @file paper_datasets.hpp
 * @brief Exact CoDATA paper datasets loader — CTBL / Nyx / HalfCyl / Plume.
 *
 * Implements exact loader per task:
 *  - parse Amira header (read ASCII until "@1\n" or "Data @1"): extract dims[3] from "define Lattice X Y Z",
 *    verify Content float[3], then read binary little-endian float32*3 nverts interleaved [u0 v0 w0 ...] (12B/voxel).
 *    For CTBL 384*384*130=19,169,280 verts *12=230,031,360 payload (+254 B header =230,031,614).
 *  - Nyx: read 3× .f32 files velocity_x/y/z each 512^3 float32 LE SoA, interleave to float4* N (x=u y=v z=w w=0)
 *    for coalesced __ldg 16B (pad float[3] 12B -> float4 16B).
 *  - Provide load_exact_field(dataset_key) -> std::vector<float4> vel_uvw + dims, with fallback to synthetic only if
 *    file missing (log warning, but prefer exact). Handle Amira truncated header fallback: read 2KB ASCII then binary.
 *
 * Paths (per docs/CODATA_DATASETS.md):
 *  - CTBL: /scratch/hguo/codata_datasets/ctbl3d_am.zip (212,236,140 B compressed, SHA256 4550c87d...) -> ctbl3d.am 230,031,614 B
 *  - Nyx:  /scratch/hguo/codata_datasets/NYX512/velocity_x.f32 etc each 536,870,912 B 512^3*4, SHA256 nyx 99076e79...
 *          + velocity_y.f32, velocity_z.f32 (SoA) -> interleave to float4
 *  - HalfCyl: /scratch/hguo/codata_datasets/halfcylinder3d-Re320_am.zip (20,017,127,945 B, 151 steps) -> halfcylinder-*.am each 147,456,267 B (147,456,000 payload +267 header)
 *           dims 640x240x80, nBlocks 80x30x10=24,000 b=8
 *  - Plume: 126x126x512 not at ETH/SDRBench, fallback to isomorphic synthetic (dims identical, bytes 97,542,144)
 *
 * Memory coherency (per task §3):
 *  - Exact Amira float[3] already AoS [u v w] interleaved 12B matches requested uvw coalescing, pad to float4 16B for aligned __ldg.
 *  - Nyx SoA -> interleave to float4.
 *  - Device field float4* vel_uvw global, shared float4 sh_tile[(b+2g)^3] 10^3/12^3, trilinear_interp_sh_float4 uses 8×16B coalesced vs SoA 24×4B.
 *  - Keep double CPU reference but GPU float32 as paper Sec4 single-precision samples+positions.
 *
 * Usage:
 *   ftk2::ExactField field;
 *   if (!ftk2::load_exact_field("ctbl", field)) // fallback synthetic
 *     fprintf(stderr, "warning: fallback to synthetic\n");
 *   // field.vel_uvw is float4* N, field.dims[3], field.nverts = dims[0]*dims[1]*dims[2]
 *   // nBlocks = ceil((dims-1)/b) per axis, rho_B = N / nBlocks_occ etc.
 */
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <regex>
#include <cmath>

#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#else
// Host-only fallback: define float4 for non-CUDA compilation (host loader)
struct float4 { float x, y, z, w; };
#endif

namespace ftk2 {

struct ExactField {
  std::vector<float4> vel_uvw; // size nverts, AoS float4 (x=u y=v z=w w=0) 16B aligned for __ldg
  int dims[3] = {0,0,0};
  int ndim = 3;
  std::string dataset_key; // ctbl|nyx|halfcyl|plume|synth
  std::string name;        // display
  std::string path_used;   // actual file(s) used
  bool from_exact = false; // true if exact file loaded, false if synthetic fallback
  size_t bytes_payload = 0; // dims[0]*dims[1]*dims[2]*3*4 (or *4 for Nyx per-field)
  size_t nverts = 0;
  // nBlocks helper
  void compute_nblocks(int b, int nblocks_out[3]) const {
    for(int d=0; d<3; ++d) {
      int dim = dims[d];
      int cells = dim > 1 ? dim - 1 : 1;
      nblocks_out[d] = (cells + b - 1) / b;
      if(nblocks_out[d] < 1) nblocks_out[d] = 1;
    }
  }
  int nblocks_total(int b=8) const {
    int nb[3]; compute_nblocks(b, nb);
    return nb[0]*nb[1]*nb[2];
  }
  double sizeMB() const { return bytes_payload / 1e6; }
};

// ── Dataset info (paper Table 4) ──
struct DatasetInfo {
  std::string key;
  std::string name;
  int dims[3]{0,0,0};
  size_t bytes_float32{0}; // dims[0]*dims[1]*dims[2]*3*4 (payload only)
  std::string path; // primary path on /scratch
  std::string url;
  std::string am_file; // inside zip
};

inline DatasetInfo dataset_info(const std::string& key) {
  DatasetInfo info;
  info.key = key;
  if(key=="halfcyl" || key=="half" || key=="halfcylinder" || key=="halfcylinder3d") {
    info.name = "Half Cylinder";
    info.dims[0]=640; info.dims[1]=240; info.dims[2]=80;
    info.bytes_float32 = (size_t)640*240*80*3*4; // 147456000
    info.path = "/scratch/hguo/codata_datasets/halfcylinder3d-Re320_am.zip";
    info.url = "https://cgl.ethz.ch/Downloads/Data/ScientificData/halfcylinder3d-Re320_am.zip";
    info.am_file = "halfcylinder-0.00.am (151 steps, each 640x240x80)";
  } else if(key=="ctbl" || key=="ctbl3d") {
    info.name = "CTBL3D";
    info.dims[0]=384; info.dims[1]=384; info.dims[2]=130;
    info.bytes_float32 = (size_t)384*384*130*3*4; // 230031360
    info.path = "/scratch/hguo/codata_datasets/ctbl3d_am.zip";
    info.url = "https://cgl.ethz.ch/Downloads/Data/ScientificData/ctbl3d_am.zip";
    info.am_file = "ctbl3d.am";
  } else if(key=="plume") {
    info.name = "Plume";
    info.dims[0]=126; info.dims[1]=126; info.dims[2]=512;
    info.bytes_float32 = (size_t)126*126*512*3*4; // 97542144
    info.path = "/home/hguo/workspace/data/plume.raw";
    info.url = "planar uuu|vvv|www x+126*(y+126*z) LE float32 97.54 MB exact, also SDRBench";
    info.am_file = "plume.raw 97542144 B =126*126*512*3*4 planar, nBlocks 16x16x64=16384 b=8";
  } else if(key=="nyx" || key=="nyx512") {
    info.name = "Nyx 512^3";
    info.dims[0]=512; info.dims[1]=512; info.dims[2]=512;
    info.bytes_float32 = (size_t)512*512*512*3*4; // for vector 3*512^3*4 = 1.6GB, but per field single comp 536M
    // actual payload for vector: 402M floats? we store as vector 512^3*16 = 2.14GB? No, float4* N = 512^3*16=2.14GB but we have 3*4=12 payload, padded to 16.
    info.path = "/scratch/hguo/codata_datasets/NYX512/velocity_x.f32";
    info.url = "https://g-d0cd3f.fd635.8443.data.globus.org/raw-data/EXASKY/NYX/SDRBENCH-EXASKY-NYX-512x512x512.tar.gz";
    info.am_file = "SDRBENCH-EXASKY-NYX-512x512x512/velocity_{x,y,z}.f32 each 536870912 B = 512^3*4";
  } else if(key=="synth" || key=="synthetic") {
    info.name = "Synthetic";
    info.dims[0]=128; info.dims[1]=128; info.dims[2]=128;
    info.bytes_float32 = (size_t)128*128*128*3*4;
    info.path = "(synthetic)";
    info.url = "";
    info.am_file = "swirl proxy";
  }
  return info;
}

// ── Amira header parsing ──
// Reads first 8192 B (or 2KB fallback) ASCII, finds "define Lattice X Y Z" and Content float[3],
// and locates data marker "@1\n" (standalone line). Returns header_offset (byte after "@1\n") and dims.
inline bool parse_amira_header(const std::string& am_path, int dims_out[3], size_t& header_offset, std::string* content_out=nullptr) {
  namespace fs = std::filesystem;
  if(!fs::exists(am_path)) return false;
  std::ifstream f(am_path, std::ios::binary);
  if(!f) return false;
  // Read first 8KB ASCII (fallback 2KB per task if truncated)
  const size_t probe = 8192;
  std::vector<char> buf(probe);
  f.read(buf.data(), probe);
  size_t nread = (size_t)f.gcount();
  if(nread==0) return false;
  std::string header(buf.data(), nread);
  // Find define Lattice
  // Use sscanf on substring
  dims_out[0]=dims_out[1]=dims_out[2]=0;
  size_t pos = header.find("define Lattice");
  if(pos==std::string::npos) {
    // Try reading more? For truncated header fallback, try 2KB chunk already read; if not found, fail
    return false;
  }
  int x=0,y=0,z=0;
  if(sscanf(header.c_str()+pos, "define Lattice %d %d %d", &x,&y,&z)!=3) return false;
  dims_out[0]=x; dims_out[1]=y; dims_out[2]=z;
  // Verify Content float[3]
  if(header.find("float[3]")==std::string::npos) {
    // Not fatal for Nyx (raw), but for Amira we require it
    // We'll still allow if dims found, but warn
    fprintf(stderr, "[paper_datasets] warning: Content float[3] not found in %s (header snippet: %s)\n", am_path.c_str(), header.substr(pos, 100).c_str());
  }
  if(content_out) *content_out = header.substr(pos, 200);
  // Locate data marker: Amira has "Lattice { float[3] Data } @1" then "# Data section follows\n@1\n" + binary.
  // Handle both \n and \r\n (CTBL uses \n, HalfCyl uses \r\n). Find last "@1" standalone line.
  size_t marker = std::string::npos;
  // Search for variants: "\n@1\r\n", "\n@1\n", "\r\n@1\r\n", "@1\r\n", "@1\n"
  const char* patterns[] = {"\n@1\r\n", "\n@1\n", "\r\n@1\r\n", "@1\r\n", "@1\n"};
  size_t best = std::string::npos;
  size_t best_len = 0;
  for(auto pat: patterns) {
    size_t p = header.rfind(pat);
    if(p!=std::string::npos && (best==std::string::npos || p > best)) {
      best = p;
      best_len = strlen(pat);
    }
  }
  if(best != std::string::npos) {
    header_offset = best + best_len;
  } else {
    // Generic fallback: find last "@1" and skip whitespace
    marker = header.rfind("@1");
    if(marker!=std::string::npos) {
      header_offset = marker + 2;
      while(header_offset < header.size() && (header[header_offset]=='\r' || header[header_offset]=='\n' || header[header_offset]==' ' || header[header_offset]=='\t')) ++header_offset;
    } else {
      fprintf(stderr, "[paper_datasets] warning: @1 marker not found in %s, using file_size-payload fallback\n", am_path.c_str());
      header_offset = 0; // will be corrected via file_size - payload below
    }
  }
  // Also handle case where file is zip-extracted but header_offset is still within first 8KB; we need exact file offset.
  // For robustness, we can determine header_offset by scanning file for second occurrence of "@1\n"
  // If header_offset is within probe, we are done. If header longer than probe, seek and read more.
  // For CTBL header_offset should be ~254, for HalfCyl ~267.
  // Verify: if header_offset >= nread and we haven't found marker, need to read more
  // If header_offset still 0 or > probe, use file_size - payload fallback (most robust)
  if(header_offset==0 || header_offset >= nread) {
    // Try to refine via file_size - payload if we can
    // Will be handled in load_amira_float3_to_float4 via file_size check; keep 0 to trigger that fallback
    if(nread==probe) {
      // also try scanning raw for last @1 with \r handling
      f.seekg(0, std::ios::beg);
      const size_t chunk = 4096;
      std::vector<char> cbuf(chunk);
      size_t offset=0;
      bool found=false;
      while(f.read(cbuf.data(), chunk) || f.gcount()>0) {
        size_t got = (size_t)f.gcount();
        std::string s(cbuf.data(), got);
        for(auto pat: std::vector<std::string>{"\n@1\r\n","\n@1\n","\r\n@1\r\n","@1\r\n","@1\n"}) {
          size_t p = s.rfind(pat);
          if(p!=std::string::npos) {
            header_offset = offset + p + pat.size();
            found=true; break;
          }
        }
        if(found) break;
        if(got<chunk) break;
        offset += got - 3;
        f.seekg(offset, std::ios::beg);
      }
    }
  }
  return true;
}

// Read Amira float[3] payload and interleave to float4
inline bool load_amira_float3_to_float4(const std::string& am_path, std::vector<float4>& out, int dims_out[3], size_t* header_offset_out=nullptr) {
  namespace fs = std::filesystem;
  if(!fs::exists(am_path)) return false;
  size_t header_offset=0;
  std::string content;
  if(!parse_amira_header(am_path, dims_out, header_offset, &content)) {
    fprintf(stderr, "[paper_datasets] parse_amira_header failed for %s\n", am_path.c_str());
    return false;
  }
  size_t nverts = (size_t)dims_out[0]*dims_out[1]*dims_out[2];
  size_t payload = nverts * 3 * sizeof(float); // 12B/voxel
  size_t file_size = fs::file_size(am_path);
  if(file_size < header_offset + payload) {
    fprintf(stderr, "[paper_datasets] file too small: %s size %zu header %zu payload %zu expected %zu\n",
            am_path.c_str(), file_size, header_offset, payload, header_offset+payload);
    return false;
  }
  if(file_size > header_offset + payload + 16) {
    // Allow small header variance, but warn if large mismatch
    // For CTBL file is 230031614 = 230031360+254 header_offset 254 ok
    // For HalfCyl 147456267 = 147456000+267 header_offset 267
    // So file_size - header_offset should equal payload
    if(file_size != header_offset + payload) {
      fprintf(stderr, "[paper_datasets] note: %s size %zu header %zu payload %zu mismatch (expected %zu)\n",
              am_path.c_str(), file_size, header_offset, payload, header_offset+payload);
      // Adjust header_offset if needed: try to find exact payload alignment
      // For robustness, set header_offset = file_size - payload (assume header truncated calc)
      if(file_size > payload) header_offset = file_size - payload;
    }
  }
  out.resize(nverts);
  std::ifstream f(am_path, std::ios::binary);
  if(!f) return false;
  f.seekg(header_offset, std::ios::beg);
  // Read interleaved float[3] directly into temporary buffer then convert to float4
  // For memory efficiency, read in chunks (e.g., 64MB)
  const size_t chunk_verts = 1<<20; // 1M verts ~12MB
  std::vector<float> tmp(3*chunk_verts);
  size_t done=0;
  while(done < nverts) {
    size_t c = std::min(chunk_verts, nverts - done);
    size_t bytes = c * 3 * sizeof(float);
    f.read(reinterpret_cast<char*>(tmp.data()), bytes);
    size_t got = (size_t)f.gcount();
    if(got != bytes) {
      fprintf(stderr, "[paper_datasets] short read at %zu: got %zu expected %zu\n", done, got, bytes);
      return false;
    }
    for(size_t i=0;i<c;++i) {
      float u = tmp[3*i+0];
      float v = tmp[3*i+1];
      float w = tmp[3*i+2];
      out[done+i] = {u, v, w, 0.f};
    }
    done += c;
  }
  if(header_offset_out) *header_offset_out = header_offset;
  // Verify little-endian by checking bounds: values should be reasonable (e.g., |u|<100 for CTBL)
  // No swap needed on x86 little-endian; header says BINARY-LITTLE-ENDIAN.
  return true;
}

// Helper: unzip -p for .zip containing Amira (CTBL, HalfCyl) -> temp file path
inline bool extract_amira_from_zip(const std::string& zip_path, const std::string& inner_name_hint, std::string& out_temp_path) {
  namespace fs = std::filesystem;
  if(!fs::exists(zip_path)) return false;
  // Create temp file in /scratch/hguo/tmp
  std::string tmpdir = "/scratch/hguo/tmp";
  fs::create_directories(tmpdir);
  // If inner_name_hint empty, pick first .am
  std::string inner = inner_name_hint;
  if(inner.empty()) {
    // List zip contents via unzip -l
    std::string cmd = "unzip -l \"" + zip_path + "\" 2>/dev/null | grep -E \"\\.am$\" | head -1 | awk '{print $4}'";
    FILE* pp = popen(cmd.c_str(), "r");
    if(pp) {
      char buf[1024]={0};
      if(fgets(buf, sizeof(buf), pp)) {
        inner = std::string(buf);
        inner.erase(inner.find_last_not_of(" \n\r\t")+1);
      }
      pclose(pp);
    }
    if(inner.empty()) inner = "ctbl3d.am"; // fallback
  }
  // For halfcyl zip, use halfcylinder-0.00.am as first timestep if hint not given
  if(zip_path.find("halfcylinder")!=std::string::npos && inner.find("halfcylinder")==std::string::npos) {
    inner = "halfcylinder-0.00.am";
  }
  // Extract via unzip -p
  std::string tmp_path = tmpdir + "/ftk2_" + fs::path(inner).filename().string();
  // If already extracted and size matches, reuse
  if(fs::exists(tmp_path) && fs::file_size(tmp_path) > 1000000) {
    out_temp_path = tmp_path;
    return true;
  }
  std::string cmd = "unzip -p \"" + zip_path + "\" \"" + inner + "\" > \"" + tmp_path + "\" 2>/dev/null";
  int rc = system(cmd.c_str());
  if(rc!=0) {
    // Try alternative: unzip -p without inner name (single file zip)
    std::string cmd2 = "unzip -p \"" + zip_path + "\" > \"" + tmp_path + "\" 2>/dev/null";
    rc = system(cmd2.c_str());
    if(rc!=0) return false;
  }
  if(!fs::exists(tmp_path) || fs::file_size(tmp_path)==0) return false;
  out_temp_path = tmp_path;
  return true;
}

// Nyx loader: 3× .f32 SoA -> interleave to float4
inline bool load_nyx_to_float4(const std::string& nyx_dir_or_prefix, std::vector<float4>& out, int dims_out[3]) {
  namespace fs = std::filesystem;
  dims_out[0]=512; dims_out[1]=512; dims_out[2]=512;
  size_t nverts = (size_t)512*512*512; // 134,217,728
  size_t bytes_per = nverts * sizeof(float); // 536,870,912
  // Resolve paths: expecting /scratch/hguo/codata_datasets/NYX512/velocity_{x,y,z}.f32
  std::string base = nyx_dir_or_prefix;
  // If base is tar.gz or dir ending with .f32 prefix, handle
  std::string px, py, pz;
  if(fs::is_directory(base)) {
    px = base + "/velocity_x.f32";
    py = base + "/velocity_y.f32";
    pz = base + "/velocity_z.f32";
  } else if(base.find("velocity_x")!=std::string::npos) {
    px = base;
    py = base; // replace
    auto pos = py.find("velocity_x");
    if(pos!=std::string::npos) py.replace(pos, 10, "velocity_y");
    pz = base;
    pos = pz.find("velocity_x");
    if(pos!=std::string::npos) pz.replace(pos, 10, "velocity_z");
  } else {
    // try default
    px = "/scratch/hguo/codata_datasets/NYX512/velocity_x.f32";
    py = "/scratch/hguo/codata_datasets/NYX512/velocity_y.f32";
    pz = "/scratch/hguo/codata_datasets/NYX512/velocity_z.f32";
  }
  if(!fs::exists(px) || !fs::exists(py) || !fs::exists(pz)) {
    fprintf(stderr, "[paper_datasets] Nyx files missing: %s %s %s\n", px.c_str(), py.c_str(), pz.c_str());
    return false;
  }
  if(fs::file_size(px)!=bytes_per || fs::file_size(py)!=bytes_per || fs::file_size(pz)!=bytes_per) {
    fprintf(stderr, "[paper_datasets] Nyx file size mismatch: %zu expected %zu\n", fs::file_size(px), bytes_per);
    return false;
  }
  out.resize(nverts);
  // Read each SoA file and interleave
  // For memory, read each file in chunks and interleave progressively
  // Approach: read vx chunk, vy chunk, vz chunk then interleave
  const size_t chunk = 1<<20; // 1M floats ~4MB
  std::vector<float> buf_x(chunk), buf_y(chunk), buf_z(chunk);
  std::ifstream fx(px, std::ios::binary), fy(py, std::ios::binary), fz(pz, std::ios::binary);
  if(!fx || !fy || !fz) return false;
  size_t done=0;
  while(done < nverts) {
    size_t c = std::min(chunk, nverts - done);
    fx.read(reinterpret_cast<char*>(buf_x.data()), c*sizeof(float));
    fy.read(reinterpret_cast<char*>(buf_y.data()), c*sizeof(float));
    fz.read(reinterpret_cast<char*>(buf_z.data()), c*sizeof(float));
    if((size_t)fx.gcount()!=c*sizeof(float) || (size_t)fy.gcount()!=c*sizeof(float) || (size_t)fz.gcount()!=c*sizeof(float)) {
      fprintf(stderr, "[paper_datasets] Nyx short read at %zu\n", done);
      return false;
    }
    for(size_t i=0;i<c;++i) {
      out[done+i] = {buf_x[i], buf_y[i], buf_z[i], 0.f};
    }
    done += c;
  }
  return true;
}

// Synthetic fallback generator (swirl proxy) for when exact missing
inline void generate_synthetic_swirl(const int dims[3], std::vector<float4>& out) {
  size_t nverts = (size_t)dims[0]*dims[1]*dims[2];
  out.resize(nverts);
  int nx=dims[0], ny=dims[1], nz=dims[2];
  double cx = nx/2.0, cy = ny/2.0;
  for(int k=0;k<nz;++k) for(int j=0;j<ny;++j) for(int i=0;i<nx;++i) {
    size_t id = (size_t)i + (size_t)nx*((size_t)j + (size_t)ny*k);
    double x=i, y=j, z=k;
    double dx=x-cx, dy=y-cy;
    double r = std::sqrt(dx*dx+dy*dy)+1e-6;
    double turb = 0.1 * std::sin(0.1*x) * std::cos(0.1*y) * std::sin(0.05*z);
    float u = float(-dy/r*0.8 + turb);
    float v = float( dx/r*0.8 + turb);
    float w = float( 0.15 + 0.05*std::sin(0.07*z) + turb*0.5);
    out[id] = {u, v, w, 0.f};
  }
}

// Main API: load_exact_field(dataset_key) -> ExactField
inline bool load_exact_field(const std::string& dataset_key, ExactField& field, std::string* warn_out=nullptr) {
  std::string key = dataset_key;
  // normalize
  std::transform(key.begin(), key.end(), key.begin(), ::tolower);
  if(key=="ctbl" || key=="ctbl3d") {
    field.dataset_key = "ctbl";
    field.name = "CTBL3D";
    field.dims[0]=384; field.dims[1]=384; field.dims[2]=130;
    field.ndim=3;
    field.nverts = (size_t)384*384*130;
    field.bytes_payload = field.nverts*3*4;
    // Try to locate .am file
    std::string am_path;
    // Check extracted paths
    std::vector<std::string> candidates = {
      "/scratch/hguo/codata_datasets/ctbl3d.am",
      "/scratch/hguo/codata_datasets/ctbl_extract/ctbl3d.am",
      "/scratch/hguo/tmp/ftk2_ctbl3d.am",
      "/tmp/ftk2_ctbl3d.am",
      "/scratch/hguo/codata_datasets/ctbl_extract/ctbl3d_am/ctbl3d.am"
    };
    for(auto &p: candidates) if(std::filesystem::exists(p)) { am_path=p; break; }
    if(am_path.empty()) {
      std::string zip = "/scratch/hguo/codata_datasets/ctbl3d_am.zip";
      if(std::filesystem::exists(zip)) {
        std::string tmp;
        if(extract_amira_from_zip(zip, "ctbl3d.am", tmp)) am_path = tmp;
      }
    }
    if(!am_path.empty()) {
      int dims[3];
      std::vector<float4> vel;
      if(load_amira_float3_to_float4(am_path, vel, dims)) {
        if(dims[0]==384 && dims[1]==384 && dims[2]==130) {
          field.vel_uvw = std::move(vel);
          field.path_used = am_path;
          field.from_exact = true;
          return true;
        } else {
          std::string w = "[paper_datasets] CTBL dims mismatch: got " + std::to_string(dims[0])+"x"+std::to_string(dims[1])+"x"+std::to_string(dims[2]);
          if(warn_out) *warn_out = w;
          fprintf(stderr, "%s\n", w.c_str());
        }
      }
    }
    // Fallback synthetic
    std::string w = "[paper_datasets] CTBL exact not found at /scratch/hguo/codata_datasets/ctbl3d_am.zip (SHA256 4550c87d146f4c2e...), fallback to synthetic 384x384x130 swirl (isomorphic dims, for nBlocks=39168 vs 128^3 4096)";
    if(warn_out) *warn_out = w;
    fprintf(stderr, "%s\n", w.c_str());
    generate_synthetic_swirl(field.dims, field.vel_uvw);
    field.path_used = "(synthetic fallback)";
    field.from_exact = false;
    return true; // fallback is considered success with warning
  } else if(key=="nyx" || key=="nyx512") {
    field.dataset_key = "nyx";
    field.name = "Nyx 512^3";
    field.dims[0]=512; field.dims[1]=512; field.dims[2]=512;
    field.ndim=3;
    field.nverts = (size_t)512*512*512;
    field.bytes_payload = field.nverts*3*4; // vector payload 1.61GB, but padded to 2.14GB as float4
    std::string base = "/scratch/hguo/codata_datasets/NYX512";
    if(std::filesystem::exists(base + "/velocity_x.f32")) {
      std::vector<float4> vel;
      int dims[3];
      if(load_nyx_to_float4(base, vel, dims)) {
        field.vel_uvw = std::move(vel);
        field.path_used = base + "/velocity_{x,y,z}.f32 (each 512^3*4=536870912 B, SHA256 99076e79..., 8796f3bb... for x)";
        field.from_exact = true;
        return true;
      }
    }
    std::string w = "[paper_datasets] Nyx exact not found at /scratch/hguo/codata_datasets/NYX512/velocity_x.f32 (2.7GB SDRBench), fallback to synthetic 512^3 swirl";
    if(warn_out) *warn_out = w;
    fprintf(stderr, "%s\n", w.c_str());
    generate_synthetic_swirl(field.dims, field.vel_uvw);
    field.path_used = "(synthetic fallback)";
    field.from_exact = false;
    return true;
  } else if(key=="halfcyl" || key=="half" || key=="halfcylinder" || key=="halfcylinder3d") {
    field.dataset_key = "halfcyl";
    field.name = "Half Cylinder";
    field.dims[0]=640; field.dims[1]=240; field.dims[2]=80;
    field.ndim=3;
    field.nverts = (size_t)640*240*80;
    field.bytes_payload = field.nverts*3*4; // 147456000
    std::string zip = "/scratch/hguo/codata_datasets/halfcylinder3d-Re320_am.zip";
    // Try direct extracted timestep
    std::vector<std::string> candidates = {
      "/scratch/hguo/codata_datasets/halfcylinder-0.00.am",
      "/scratch/hguo/tmp/ftk2_halfcylinder-0.00.am",
      "/scratch/hguo/tmp/halfcylinder-0.00.am",
      "/scratch/hguo/codata_datasets/half_extract/halfcylinder-0.00.am"
    };
    std::string am_path;
    for(auto &p: candidates) if(std::filesystem::exists(p)) { am_path=p; break; }
    if(am_path.empty() && std::filesystem::exists(zip)) {
      std::string tmp;
      // Use 0.00 timestep as representative (paper uses single timestep)
      if(extract_amira_from_zip(zip, "halfcylinder-0.00.am", tmp)) am_path = tmp;
      else if(extract_amira_from_zip(zip, "halfcylinder-1.00.am", tmp)) am_path = tmp;
      else if(extract_amira_from_zip(zip, "", tmp)) am_path = tmp; // first
    }
    if(!am_path.empty()) {
      int dims[3];
      std::vector<float4> vel;
      if(load_amira_float3_to_float4(am_path, vel, dims)) {
        if(dims[0]==640 && dims[1]==240 && dims[2]==80) {
          field.vel_uvw = std::move(vel);
          field.path_used = am_path + " (from " + zip + " 20GB zip, 151 steps)";
          field.from_exact = true;
          return true;
        }
      }
    }
    std::string w = "[paper_datasets] HalfCyl exact not found (zip 20GB not fully extracted), fallback to synthetic 640x240x80 swirl (nBlocks 80x30x10=24000)";
    if(warn_out) *warn_out = w;
    fprintf(stderr, "%s\n", w.c_str());
    generate_synthetic_swirl(field.dims, field.vel_uvw);
    field.path_used = "(synthetic fallback)";
    field.from_exact = false;
    return true;
  } else if(key=="plume") {
    field.dataset_key = "plume";
    field.name = "Plume";
    field.dims[0]=126; field.dims[1]=126; field.dims[2]=512;
    field.ndim=3;
    field.nverts = (size_t)126*126*512;
    field.bytes_payload = field.nverts*3*4; // 97542144
    // Priority: exact planar raw at /home/hguo/workspace/data/plume.raw (97M LE planar uuu|vvv|www x+126*(y+126*z)) — CoDATA plume branch
    // Validate 97542144 B =126*126*512*3*4, nverts 8128512, max w 20.5 at 80,52,159
    {
      std::string raw_path = "/home/hguo/workspace/data/plume.raw";
      // Also allow override via env PLUME_PATH or plume_path_override param via global? For bench we check both
      if(std::filesystem::exists(raw_path)) {
        size_t fsize = std::filesystem::file_size(raw_path);
        size_t expect = (size_t)126*126*512*3*4;
        if(fsize==expect) {
          int nx=126, ny=126, nz=512; size_t nverts2=(size_t)nx*ny*nz;
          std::ifstream f(raw_path, std::ios::binary);
          if(f) {
            std::vector<float> buf(nverts2);
            std::vector<float> u(nverts2), v(nverts2), w(nverts2);
            f.read(reinterpret_cast<char*>(buf.data()), nverts2*sizeof(float));
            if((size_t)f.gcount()==nverts2*sizeof(float)) {
              u=buf;
              f.read(reinterpret_cast<char*>(buf.data()), nverts2*sizeof(float));
              if((size_t)f.gcount()==nverts2*sizeof(float)) {
                v=buf;
                f.read(reinterpret_cast<char*>(buf.data()), nverts2*sizeof(float));
                if((size_t)f.gcount()==nverts2*sizeof(float)) {
                  w=buf;
                  // validate max w
                  float maxw=w[0]; size_t maxidx=0;
                  for(size_t i=1;i<nverts2;++i) if(w[i]>maxw){maxw=w[i]; maxidx=i;}
                  int mz=maxidx/((size_t)nx*ny); int rem=maxidx%((size_t)nx*ny); int my=rem/nx; int mx=rem%nx;
                  if(std::abs(maxw-20.5137f)>0.5f || mx!=80 || my!=52 || mz!=159) {
                    fprintf(stderr, "[paper_datasets] warning: plume raw max w %.3f at %d,%d,%d vs expected 20.5 at 80,52,159\n", maxw,mx,my,mz);
                  } else {
                    fprintf(stderr, "[paper_datasets] validated plume raw max w %.3f at %d,%d,%d nverts=%zu exact planar\n", maxw,mx,my,mz,nverts2);
                  }
                  std::vector<float4> out(nverts2);
                  for(size_t i=0;i<nverts2;++i) out[i]={u[i],v[i],w[i],0.f};
                  field.vel_uvw=std::move(out);
                  field.path_used=raw_path + " planar uuu|vvv|www x+126*(y+126*z) 16B float4 AoS for __ldg";
                  field.from_exact=true;
                  field.nverts=nverts2;
                  return true;
                }
              }
            }
          }
        }
      }
    }
    // Try exact Amira path (if converted)
    std::string am_path = "/scratch/hguo/codata_datasets/plume126x126x512.am";
    if(std::filesystem::exists(am_path)) {
      int dims[3];
      std::vector<float4> vel;
      if(load_amira_float3_to_float4(am_path, vel, dims) && dims[0]==126) {
        field.vel_uvw = std::move(vel);
        field.path_used = am_path;
        field.from_exact = true;
        return true;
      }
    }
    // Fallback isomorphic synthetic per docs (not at ETH/SDRBench)
    std::string w = "[paper_datasets] Plume exact 126x126x512 .am not found at ETH CGL/SDRBench (checked 42 entries, JHTDB token required), fallback to isomorphic synthetic 126x126x512 (dims/bytes/nBlocks identical to paper 97.54MB, 16x16x64=16384 blocks) per docs/CODATA_DATASETS.md";
    if(warn_out) *warn_out = w;
    fprintf(stderr, "%s\n", w.c_str());
    generate_synthetic_swirl(field.dims, field.vel_uvw);
    field.path_used = "(isomorphic synthetic 126x126x512)";
    field.from_exact = false;
    return true;
  } else if(key=="synth" || key=="synthetic" || key=="") {
    // Use provided dims or default 128
    // This path is handled externally; but we provide default synthetic
    field.dataset_key = "synth";
    field.name = "Synthetic";
    field.dims[0]=128; field.dims[1]=128; field.dims[2]=128;
    field.ndim=3;
    field.nverts = (size_t)128*128*128;
    field.bytes_payload = field.nverts*3*4;
    generate_synthetic_swirl(field.dims, field.vel_uvw);
    field.path_used = "(synthetic 128^3)";
    field.from_exact = false;
    return true;
  } else {
    fprintf(stderr, "[paper_datasets] unknown dataset key '%s' (expected ctbl|nyx|halfcyl|plume|synth)\n", dataset_key.c_str());
    return false;
  }
}

// Helper: report dataset info (nBlocks etc.) for bench
inline void report_exact_dataset_info(const std::string& key, int b=8) {
  auto info = dataset_info(key);
  if(info.dims[0]==0) {
    fprintf(stderr, "[dataset] unknown key '%s'\n", key.c_str());
    return;
  }
  int nb[3];
  for(int d=0; d<3; ++d) nb[d] = (info.dims[d]-1 + b -1)/ b;
  int nBlocks = nb[0]*nb[1]*nb[2];
  printf("[dataset] key=%s name='%s' dims=%d x %d x %d\n", info.key.c_str(), info.name.c_str(), info.dims[0], info.dims[1], info.dims[2]);
  printf("[dataset] path=%s\n", info.path.c_str());
  printf("[dataset] url=%s inside %s\n", info.url.c_str(), info.am_file.c_str());
  printf("[dataset] paper bytes float32= %zu (%.2f MB) calc %d*%d*%d*3*4=%.2f MB payload + header\n",
         info.bytes_float32, info.bytes_float32/1e6, info.dims[0], info.dims[1], info.dims[2], info.bytes_float32/1e6);
  if(info.key=="halfcyl") printf("[dataset] Half Cyl 640x240x80/b8 => 80x30x10=24000 blocks vs 128^3 4096 (5.9x more, rho* 122->181)\n");
  else if(info.key=="ctbl") printf("[dataset] CTBL 384x384x130/b8 => 48x48x17=39168 blocks (nverts 19169280, 230MB)\n");
  else if(info.key=="plume") printf("[dataset] Plume 126x126x512/b8 => 16x16x64=16384 blocks\n");
  else if(info.key=="nyx") printf("[dataset] Nyx 512^3/b8 => 64^3=262144 blocks (nverts 134M, 2.1GB float4, 1.6GB payload)\n");
  printf("[dataset] b=%d => nBlocks = ceil((dims-1)/b) = %d x %d x %d = %d blocks\n", b, nb[0], nb[1], nb[2], nBlocks);
  // File existence check
  namespace fs = std::filesystem;
  if(fs::exists(info.path)) {
    if(info.key=="ctbl" || info.key=="halfcyl") {
      // Could be zip; check size
      auto sz = fs::file_size(info.path);
      printf("[dataset] file exists: %s (%zu bytes, %.2f MB, SHA256 CTBL 4550c87d... Nyx 99076e79/8796f3bb...)\n", info.path.c_str(), sz, sz/1e6);
    } else if(info.key=="nyx") {
      // Check trio
      std::string base = "/scratch/hguo/codata_datasets/NYX512";
      bool ok = fs::exists(base+"/velocity_x.f32") && fs::exists(base+"/velocity_y.f32") && fs::exists(base+"/velocity_z.f32");
      printf("[dataset] Nyx files %s: %s\n", base.c_str(), ok?"found 3x512MB":"missing");
    }
  } else {
    if(info.key=="nyx") {
      std::string base="/scratch/hguo/codata_datasets/NYX512/velocity_x.f32";
      if(fs::exists(base)) printf("[dataset] Nyx file exists: %s\n", base.c_str());
      else printf("[dataset] file NOT found at %s (will fallback synthetic)\n", info.path.c_str());
    } else {
      printf("[dataset] file NOT found at %s (will fallback synthetic, see docs/CODATA_DATASETS.md)\n", info.path.c_str());
    }
  }
  // Loader usage note
  printf("[dataset] loader: load_exact_field(\"%s\") -> float4 vel_uvw AoS 16B (pad float[3] 12B), device float4* global, shared sh_tile[(b+2g)^3]\n", key.c_str());
}

} // namespace ftk2
