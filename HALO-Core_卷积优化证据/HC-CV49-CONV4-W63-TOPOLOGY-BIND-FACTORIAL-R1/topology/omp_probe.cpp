#include <omp.h>
#include <sched.h>
#include <cstdio>
int main() {
#pragma omp parallel num_threads(8)
  {
    std::printf("thread=%d cpu=%d\n", omp_get_thread_num(), sched_getcpu());
  }
  return 0;
}
