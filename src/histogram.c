#include <VapourSynth4.h>

void VS_CC classicCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi);
void VS_CC levelsCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi);
void VS_CC colorCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi);
void VS_CC color2Create(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi);
void VS_CC lumaCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi);
void VS_CC waveformCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi);


VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    vspapi->configPlugin("com.nodame.histogram", "hist", "VapourSynth Histogram Plugin", VS_MAKE_VERSION(2, 2), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction("Classic", "clip:vnode;", "clip:vnode;", classicCreate, NULL, plugin);
    vspapi->registerFunction("Levels", "clip:vnode;factor:float:opt;log:int:opt;ticks:int:opt;rangebars:int:opt;scale:int:opt;", "clip:vnode;", levelsCreate, NULL, plugin);
    vspapi->registerFunction("Color", "clip:vnode;log:int:opt;", "clip:vnode;", colorCreate, NULL, plugin);
    vspapi->registerFunction("Color2", "clip:vnode;log:int:opt;", "clip:vnode;", color2Create, NULL, plugin);
    vspapi->registerFunction("Luma", "clip:vnode;shift:int:opt;sawtooth:int:opt;", "clip:vnode;", lumaCreate, NULL, plugin);
    vspapi->registerFunction("Waveform", "clip:vnode;gain:float:opt;dynamic:int:opt;zones:int:opt;", "clip:vnode;", waveformCreate, NULL, plugin);
}
