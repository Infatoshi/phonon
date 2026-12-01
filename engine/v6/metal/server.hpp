// phonon_metal local HTTP server (see server.mm)
#pragma once
#include "engine.hpp"

namespace pm {
int serve(Engine & eng, int port, int default_topk);
}
