// Tracy's message CSV omits named allocation pools. Export the TT-Metal buffer
// lifetimes using the same clock as the dispatch messages in the capture.
#include <TracyFileRead.hpp>
#include <TracyWorker.hpp>
#include <iostream>
#include <memory>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::unique_ptr<tracy::FileRead> input(tracy::FileRead::Open(argv[1]));
    if (!input) return 1;
    tracy::Worker worker(*input);
    std::cout << "pool,address,bytes,alloc_ns,free_ns\n";
    for (const auto& [id, pool] : worker.GetMemNameMap()) {
        if (!id) continue;
        std::string_view name(worker.GetString(id));
        if (!name.starts_with("Device ")) continue;
        for (const auto& event : pool->data) {
            std::cout << name << ',' << event.Ptr() << ',' << event.Size() << ','
                      << event.TimeAlloc() << ',' << event.TimeFree() << '\n';
        }
    }
}
