// Whether the tree has the lamp end's light maps on the card (lamp_device), whose arrays the exporter hands over as they are.
#pragma once
#if defined(BCU_TREE_EXPORT) && __has_include("src/kept/lamp/lamp_device.hpp")
#include "src/kept/lamp/lamp_device.hpp"
#define BCU_LAMP_ON_CARD 1
#endif
