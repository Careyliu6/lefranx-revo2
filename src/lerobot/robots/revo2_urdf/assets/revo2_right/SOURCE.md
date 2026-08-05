# Revo 2 right-hand model source

This directory packages the official right-hand URDF and exactly the right-hand
mesh files it references from BrainCo's `revo2_description` repository at
commit `8ca54d21e6a299182586c54a42e05ed4520fc67f`.

The only local transformation is replacing
`package://revo2_description/meshes/revo2_right_hand/...` mesh URIs with
package-local `../meshes/...` relative paths so PyBullet can load the model.
The upstream license is preserved verbatim in `LICENSE`.
