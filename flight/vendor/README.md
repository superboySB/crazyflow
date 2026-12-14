# Upstream modules

These three files are unmodified. The directory layout lets the reference wrapper resolve its SADL imports. No language model, external checkpoint or LIBERO installation is required.

| Source | File | SHA-256 |
|---|---|---|
| [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa/tree/06d9d051a2b2f953822b526c07afe4f863726a92) | [src/cka_losses.py](src/cka_losses.py) | 80a694482d4e26804597579f030f698fa2bde1a438b1adc6d04d5c04089bb685 |
| [SADL](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda) | [module.py](third_party/SADL/src/model/module.py) | aaae604d9d66159543c1c141dc3e3f95e9dabfb3d81ec3245aa734d66752b436 |
| SADL, same revision | [regularizers.py](third_party/SADL/src/model/collapse_study/regularizers.py) | bd39bc1dc872d71d1698fadffc6fa1409357d6f8e5deec20970ef71f21700a7e |

The [MIT license](LICENSE) covers the upstream losses and the adapted objective in [train.py](../train.py). See also the [SADL license](third_party/SADL/LICENSE), [attribution](third_party/SADL/NOTICE.md) and [LeWM license](third_party/SADL/third_party/LeWM-MIT-LICENSE.txt).
