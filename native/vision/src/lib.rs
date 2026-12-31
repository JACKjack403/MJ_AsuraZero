//! 仅统计当前 BGR 裁片的牌底像素，不持有任何帧或模型状态。

fn count_face(data: &[u8]) -> usize {
    data.chunks_exact(3)
        .filter(|pixel| {
            let [b, g, r] = [pixel[0], pixel[1], pixel[2]];
            let low = b.min(g).min(r);
            let high = b.max(g).max(r);
            low > 116 && high - low < 85
        })
        .count()
}

#[no_mangle]
pub extern "C" fn asura_vision_abi() -> u32 {
    1
}

/// # Safety
/// 调用方在返回前须持有至少 len 字节的不可变连续 BGR 数据。
/// 支持的单裁片上限为 1 MiB，拒绝不完整的像素。
#[no_mangle]
pub unsafe extern "C" fn asura_face_pixels(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 || len > 1024 * 1024 || len % 3 != 0 {
        return -1;
    }
    // Python 端传入 bytes 及其实际长度，不接收 NumPy 的裸地址或跨行步长。
    let data = unsafe { std::slice::from_raw_parts(ptr, len) };
    count_face(data) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundaries() {
        for low in 0..=255u8 {
            for high in low..=255u8 {
                let hit = usize::from(low >= 117 && high - low <= 84);
                for p in [[low, high, low], [high, low, high], [low, low, high]] {
                    assert_eq!(count_face(&p), hit);
                }
            }
        }
    }

    #[test]
    fn invalid_inputs_never_read_memory() {
        let p = [0u8; 2];
        unsafe {
            assert_eq!(asura_face_pixels(std::ptr::null(), 3), -1);
            assert_eq!(asura_face_pixels(p.as_ptr(), 0), -1);
            assert_eq!(asura_face_pixels(p.as_ptr(), p.len()), -1);
            let oversize = vec![0u8; 1024 * 1024 + 2];
            assert_eq!(asura_face_pixels(oversize.as_ptr(), oversize.len()), -1);
        }
    }
}
