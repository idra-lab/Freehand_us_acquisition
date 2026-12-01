#pragma once
// Restricted reader for the lossless xyz/rgb schema written by the session exporter.
#include <minizip/unzip.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

struct NpzCloud {
  std::vector<float> xyz;
  std::vector<unsigned char> rgb;
};

inline std::vector<unsigned char> readCloudZipArray(unzFile file, const char *name) {
  if (unzLocateFile(file,name,1)!=UNZ_OK) throw std::runtime_error("NPZ missing array: "+std::string(name));
  unz_file_info64 info{};
  if (unzGetCurrentFileInfo64(file,&info,nullptr,0,nullptr,0,nullptr,0)!=UNZ_OK ||
      info.uncompressed_size>120000256 || unzOpenCurrentFile(file)!=UNZ_OK)
    throw std::runtime_error("Invalid or oversized NPZ array");
  std::vector<unsigned char> bytes(static_cast<size_t>(info.uncompressed_size));
  size_t offset=0;
  while(offset<bytes.size()) {
    int got=unzReadCurrentFile(file,bytes.data()+offset,static_cast<unsigned>(std::min(size_t(65536),bytes.size()-offset)));
    if(got<=0) { unzCloseCurrentFile(file); throw std::runtime_error("Truncated NPZ array"); }
    offset+=static_cast<size_t>(got);
  }
  if(unzCloseCurrentFile(file)!=UNZ_OK) throw std::runtime_error("NPZ checksum failed");
  return bytes;
}

struct CloudNpyView { size_t offset, count; };
inline CloudNpyView parseCloudNpy(const std::vector<unsigned char> &b, const std::string &dtype, size_t item_size) {
  if(b.size()<10 || std::memcmp(b.data(),"\x93NUMPY",6)!=0) throw std::runtime_error("Invalid NPY magic");
  size_t base=0, length=0;
  if(b[6]==1 && b[7]==0) { base=10; length=size_t(b[8])+(size_t(b[9])<<8); }
  else if((b[6]==2 || b[6]==3) && b[7]==0 && b.size()>=12) {
    base=12; for(size_t i=0;i<4;++i) length|=size_t(b[8+i])<<(8*i);
  } else throw std::runtime_error("Unsupported NPY version");
  if(length>65536 || base+length>b.size()) throw std::runtime_error("Invalid NPY header length");
  const std::string h(reinterpret_cast<const char*>(b.data()+base),length);
  std::smatch match;
  if(!std::regex_search(h,match,std::regex("'descr'\\s*:\\s*'([^']+)'")) || match[1]!=dtype ||
     !std::regex_search(h,std::regex("'fortran_order'\\s*:\\s*False")) ||
     !std::regex_search(h,match,std::regex("'shape'\\s*:\\s*\\(\\s*([0-9]+)\\s*,\\s*3\\s*,?\\s*\\)")))
    throw std::runtime_error("Unsupported cloud array; expected C-order Nx3 "+dtype);
  const auto count=std::stoull(match[1]);
  if(count>10000000 || b.size()-(base+length)!=count*3*item_size)
    throw std::runtime_error("Invalid cloud array size");
  return {base+length,static_cast<size_t>(count)};
}

inline NpzCloud readNpzCloud(const std::string &path) {
  unzFile file=unzOpen64(path.c_str());
  if(!file) throw std::runtime_error("Cannot open NPZ cloud: "+path);
  struct Close { unzFile file; ~Close(){unzClose(file);} } close{file};
  const auto xyz=readCloudZipArray(file,"xyz.npy");
  const auto x=parseCloudNpy(xyz,"<f4",4);
  const uint16_t endian=1;
  if(*reinterpret_cast<const uint8_t*>(&endian)!=1) throw std::runtime_error("NPZ reader requires little-endian host");
  NpzCloud cloud;
  cloud.xyz.resize(x.count*3); cloud.rgb.assign(x.count*3,200);
  if(x.count) std::memcpy(cloud.xyz.data(),xyz.data()+x.offset,cloud.xyz.size()*4);
  if(unzLocateFile(file,"rgb.npy",1)==UNZ_OK) {
    const auto rgb=readCloudZipArray(file,"rgb.npy");
    const auto c=parseCloudNpy(rgb,"|u1",1);
    if(x.count!=c.count) throw std::runtime_error("NPZ coordinate/color counts differ");
    if(x.count) std::memcpy(cloud.rgb.data(),rgb.data()+c.offset,cloud.rgb.size());
  }
  return cloud;
}
