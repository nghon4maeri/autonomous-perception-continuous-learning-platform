import { useSyncExternalStore } from 'react'

export type Language = 'vi' | 'en'

const vi = {
  toContent: 'Đến nội dung', screens: 'Màn hình', language: 'Ngôn ngữ', loading: 'Đang đọc dữ liệu', retry: 'Thử lại', close: 'Đóng',
  nav: { loop: 'Vòng học', frames: 'Khung hình', gate: 'Cổng duyệt', pictures: 'Ảnh để học', data: 'Dữ liệu' },
  errors: {
    offline: 'Không nối được với máy chủ của bảng điều khiển', unreadable: 'Máy chủ trả về dữ liệu không đọc được',
    unavailable: 'Không đọc được dữ liệu, xem log của máy chủ', not_found: 'Không tìm thấy mục này',
  } as Record<string, string>,
  copyRun: (id: string) => `Chép mã lần chạy ${id}`, copied: 'Đã chép mã lần chạy',
  points: (v: string) => `${v} điểm`,
  splits: { train: 'Huấn luyện', val: 'Kiểm tra' } as Record<string, string>,
  /** Why a frame of the log was picked, src/platform/training/hard_cases.py. Used in the middle of a sentence. */
  signals: { confidence: 'khung chưa chắc chắn', fragmentation: 'vật bị mất dấu một ảnh', camera_lidar: 'vật chỉ LiDAR thấy', anomaly: 'độ sáng hoặc độ nét khác thường', vlm: 'cảnh bất thường' } as Record<string, string>,
  classes: {
    Car: 'Xe hơi', Van: 'Xe van', Pedestrian: 'Người đi bộ', Person: 'Người ngồi', Person_sitting: 'Người ngồi', Cyclist: 'Người đi xe đạp',
    Truck: 'Xe tải', Tram: 'Tàu điện', Misc: 'Vật khác',
  } as Record<string, string>,
  strategies: {
    'random-42': 'Ngẫu nhiên, seed 42', 'random-43': 'Ngẫu nhiên, seed 43', 'random-44': 'Ngẫu nhiên, seed 44',
    instability: 'Model lúng túng', novelty_diversity: 'Mới và đa dạng', log: 'Ảnh lạ trong log',
  } as Record<string, string>,
  loop: {
    title: { eligible: 'Model mới được phép thay model đang chạy', rejected: 'Model mới chưa được thay model đang chạy', none: 'Chưa có model mới nào được xét' },
    note: 'Đường đi từ ảnh đáng học đến model được chạy thật',
    pick: 'Chọn ảnh', label: 'Gán nhãn tự động', compare: 'So các cách chọn', gate: 'Cổng duyệt', nothing: 'Chưa có',
    sets: (n: string) => `${n} bộ ảnh`, newest: (d: string) => `Bộ mới nhất lấy từ ${d}`, noSets: 'Chưa có bộ ảnh nào',
    teacherGood: 'Model thầy đủ tốt', teacherBad: 'Model thầy chưa đủ tốt', noTeacher: 'Chưa đo model thầy nào', teacherFine: 'Đạt ở mọi loại vật thể',
    precision: 'Nhãn đúng', covered: 'Vật có nhãn hoặc được che', least: (what: string, found: string, need: string) => `${what}: ${found}, cần ${need}`,
    better: 'Có cách tốt hơn ngẫu nhiên', notBetter: 'Chưa cách nào được chứng minh là hơn ngẫu nhiên', noComparison: 'Chưa có kết quả', noComparisonWhy: 'Cần huấn luyện xong mọi seed của từng cách chọn',
    eligible: 'Đủ điều kiện', rejected: 'Từ chối', mayPromote: 'Người quản lý có thể đưa model lên chạy', notRun: 'Chưa chạy', noModel: 'Chưa có model nào được xét',
    open: (name: string) => `Mở ${name}`,
    unusual: 'Một khung hình lạ trong log', unusualNote: (score: string, sequence: string, frame: string, why: string) => `Độ lạ ${score}${why ? ` vì ${why}` : ' theo độ sáng và độ nét của ảnh trong log'}. Đây là ảnh gốc, chuỗi ${sequence}, khung ${frame}`, openFrame: 'Mở khung hình',
    services: 'Dịch vụ trên máy này', up: 'Đang chạy', down: 'Tắt', serviceNames: { 'Object store': 'Kho đối tượng' } as Record<string, string>,
  },
  frames: {
    sequence: 'Chuỗi', frame: 'Khung', previous: 'Khung trước', next: 'Khung sau', play: 'Phát', pause: 'Dừng', view: 'Hiển thị',
    views: { labels: 'Nhãn', model: 'Model', compare: 'So sánh' }, noModel: 'Để xem model tìm thấy gì, khởi động máy chủ với --onnx',
    right: (n: number) => `${n} đúng`, missed: (n: number) => `${n} bỏ sót`, extra: (n: number) => `${n} thừa`, unsaid: (n: number) => `${n} không xét`, split: (s: string) => `Tập theo dõi: ${s.toLowerCase()}`, missedTag: 'Bỏ sót', extraTag: 'Thừa',
    onlyThis: 'Không phải điểm số: model có thể đã học chính chuyến xe này, và vật thừa có thể là xe thật mà KITTI không gán nhãn',
    picture: (sequence: string, frame: string) => `Khung hình ${frame} của chuỗi ${sequence}`,
    above: (n: number) => `Nhìn từ trên xuống: ${n} vật quanh xe`, aboveNote: 'Trên là phía trước, vùng xám là tầm nhìn camera',
    tracks: 'Thời gian có mặt của từng vật',
    trackButton: (name: string, from: number, to: number) => `${name}, khung ${from} đến ${to}`,
    away: (d: string) => `cách ${d} m`, objects: 'Vật trong khung này, gần nhất trước', object: 'Vật', distance: 'Cách xe', ahead: 'Phía trước', left: 'Bên trái', toRight: 'Bên phải', size: 'Dài × rộng × cao', seen: 'Có mặt', seenValue: (from: number, to: number) => `Khung ${from} đến ${to}`,
    byModel: 'Model', found: 'Tìm thấy', notFound: 'Bỏ sót', notTrained: 'Model không học loại này', noBox: 'Không có hộp 3D', none: 'Khung này không có vật thể nào được gán nhãn',
    absent: 'Không có trong khung này', overTime: 'Khoảng cách theo thời gian, mét', back: 'Mọi vật trong khung',
  },
  gate: {
    note: 'Model mới chỉ được thay model đang chạy khi đạt mọi điều kiện. Người quản lý đưa model lên chạy bằng dòng lệnh, không làm ở đây.',
    none: 'Chưa có lần duyệt nào', attempt: 'Lần duyệt', eligible: 'Đủ điều kiện', rejected: (n: number) => `Từ chối, ${n} điều kiện chưa đạt`, failed: (n: number) => `${n} điều kiện chưa đạt`,
    conditions: 'Các điều kiện', states: { good: 'Đạt', bad: 'Chưa đạt', none: 'Không có số đo' }, needs: (s: string) => `Cần: ${s}`,
    names: { fair: 'So sánh cùng điều kiện', labels: 'Nguồn của nhãn', gain: 'Mức tăng từng seed', interval: 'Khoảng tin cậy 95%', latency: 'Độ trễ', carla: 'Mô phỏng CARLA', other: 'Điều kiện khác' },
    needed: {
      fair: 'ít nhất 2 cặp, cùng dữ liệu, cùng cài đặt', labels: 'người gán, hoặc model thầy đã qua kiểm tra', gain: 'mAP50 tăng ít nhất 0,5 điểm ở mỗi seed',
      interval: 'nằm trọn phía trên 0', latency: 'p99 trong ngân sách', carla: 'chạy và đạt', other: '',
    },
    pairs: (n: number) => `${n} cặp`, seed: (s: string, v: string) => `Seed ${s}: ${v}`, budget: (list: string, ms: string) => `${list}, ngân sách ${ms} ms`,
    passed: 'Đạt', noRefusal: 'Không có lý do từ chối', noMeasure: 'Lần duyệt này không có số đo', range: (low: string, high: string) => `Từ ${low} đến ${high}`,
    howMuch: 'Model mới hơn model cũ bao nhiêu', measuredOn: (split: string, drives?: number) => `Đo trên ${split}${drives ? `, khoảng tin cậy lấy mẫu lại theo ${drives} chuyến xe` : ''}`,
    chart: 'Thay đổi mAP50 của từng seed so với model cũ', chartNote: 'Chấm là từng seed, vạch đứng là trung bình, dải mờ là khoảng tin cậy. Trục ngang là thay đổi mAP50 theo điểm phần trăm', need: (v: string) => `cần ${v}`,
    added: 'Thêm ảnh từ log', table: 'mAP50 của từng cặp model', head: ['Seed', 'Model cũ', 'Model mới', 'Thay đổi', 'Lần chạy'],
    persons: {
      name: 'Người bị bỏ sót thêm', state: 'Để xem', least: (n: string, share: string) => `từ ${n} (${share})`,
      usual: (mean: string, most: string) => `Chỉ đổi seed cũng mất ${mean}, nhiều nhất ${most}`, noUsual: 'Lần duyệt này không có mốc để so',
    },
    reasons: {
      sources: { dataset_gt: 'Nhãn có sẵn của bộ dữ liệu', fixture: 'Nhãn giả để chạy thử' } as Record<string, string>,
      source: (s: string) => `${s}, chưa phải nhãn được chấp nhận`, unknownSource: (s: string) => `Nguồn "${s}"`,
      gain: (seed: string, v: string, need: string) => `Seed ${seed}: mAP50 thay đổi ${v} điểm, cần ít nhất +${need}`,
      interval: (low: string, high: string) => `Từ ${low} đến ${high}, chưa chắc là có tăng`, carla: 'Chưa chạy bài thử trong trình mô phỏng', carlaFailed: 'Không đạt bài thử trong trình mô phỏng', carlaMixed: 'Các seed được thử trên những bản ghi mô phỏng khác nhau', latency: 'Chưa đo độ trễ',
      seedLatency: (seed: string) => `Seed ${seed}: chưa đo độ trễ`, slow: (seed: string, ms: string, budget: string) => `Seed ${seed}: độ trễ p99 ${ms} ms, ngân sách ${budget} ms`,
    },
  },
  pictures: {
    none: 'Chưa có bộ ảnh nào', sets: 'Bộ ảnh', any: (name: string) => `${name}: tất cả`, clear: 'Bỏ lọc', all: 'Tất cả', time: 'Thời điểm', weather: 'Thời tiết', has: 'Có trong ảnh',
    times: { night: 'Đêm', daytime: 'Ngày', 'dawn/dusk': 'Chạng vạng', undefined: 'Không rõ' } as Record<string, string>,
    weathers: { clear: 'Trời quang', overcast: 'Nhiều mây', 'partly cloudy': 'Ít mây', rainy: 'Mưa', snowy: 'Tuyết', foggy: 'Sương mù', undefined: 'Không rõ' } as Record<string, string>,
    against: 'So với chọn ngẫu nhiên', randomIs: (v: string) => `ngẫu nhiên ${v}`, night: 'Ban đêm', wet: 'Mưa, tuyết', people: 'Người đi bộ mỗi ảnh', empty: 'Ảnh không có vật nào',
    about: {
      instability: 'Model đổi ý giữa ảnh gốc và ảnh lật ngang', novelty_diversity: 'Ảnh khác xa những ảnh đã có, và khác nhau', log: 'Khung có dấu hiệu khó trong lúc hệ thống chạy, như ảnh tối, mờ, hoặc LiDAR thấy vật mà camera không thấy. Lạ nhất đứng trước. Ảnh ở đây là ảnh gốc',
      random: 'Mốc để so: không chọn theo tiêu chí nào',
    } as Record<string, string>,
    count: (n: string, all: string) => (n === all ? `${n} ảnh` : `${n} trong ${all} ảnh`), boxes: 'Khung vật thể', pageSize: 'Cỡ ảnh', small: 'Nhỏ', large: 'Lớn',
    scores: { instability: 'Lúng túng', novelty: 'Mới', score: 'Lạ' }, missing: 'Ảnh không có trên máy này', noMatch: 'Không ảnh nào khớp với bộ lọc',
    pages: 'Trang', page: (a: string, b: string) => `Trang ${a} trên ${b}`, before: 'Trang trước', after: 'Trang sau', previous: 'Ảnh trước', next: 'Ảnh sau',
    alt: (name: string, objects: string) => `Ảnh ${name}${objects ? `: ${objects}` : ''}`, open: (name: string) => `Xem ảnh ${name}`, openFrame: (name: string) => `Mở khung hình ${name}`, noObjects: 'Không có vật thể',
    objects: 'Vật thể', name: 'Tên ảnh',
  },
  data: {
    note: 'Ảnh quay liền nhau gần giống hệt nhau. Nếu chúng nằm ở cả tập huấn luyện và tập kiểm tra thì điểm số không đáng tin, nên luôn chia theo cả chuyến quay.',
    sets: {
      kitti_object: { name: 'KITTI object', use: 'Phát hiện 2D và 3D', unit: 'chuyến xe', rule: 'Cách chia 3DOP mà các nghiên cứu về KITTI dùng chung' },
      kitti_tracking: { name: 'KITTI tracking', use: 'Theo dõi vật thể', unit: 'chuỗi', rule: 'Cách chia của dự án, vì bộ dữ liệu không chia sẵn' },
      bdd100k: { name: 'BDD100K', use: 'Thí nghiệm chọn ảnh', unit: 'nhóm quay', rule: 'Cách chia chính thức của bộ dữ liệu' },
    } as Record<string, { name: string; use: string; unit: string; rule: string }>,
    pictures: (n: string) => `${n} ảnh`, groups: (n: string, unit: string) => `${n} ${unit}`, night: (v: string) => `${v} ban đêm`, hash: 'Mã của cách chia', noHash: 'Chưa tính',
    shared: (n: string, unit: string) => `${n} ${unit} có ảnh ở cả hai tập`, separate: (unit: string) => `Không ${unit} nào ở cả hai tập`,
    sequences: 'Các chuỗi của KITTI tracking', sequencesNote: 'Thanh càng dài, chuỗi càng nhiều khung hình. Bấm để xem', open: (name: string, frames: string) => `Chuỗi ${name}, ${frames} khung hình`,
  },
}

const en: typeof vi = {
  toContent: 'Skip to content', screens: 'Screens', language: 'Language', loading: 'Loading', retry: 'Try again', close: 'Close',
  nav: { loop: 'Loop', frames: 'Frames', gate: 'Gate', pictures: 'Pictures', data: 'Data' },
  errors: {
    offline: 'The dashboard server does not answer', unreadable: 'The server sent something that cannot be read',
    unavailable: 'The data could not be read, see the log of the server', not_found: 'This does not exist',
  },
  copyRun: (id) => `Copy run id ${id}`, copied: 'Run id copied',
  points: (v) => `${v} points`,
  splits: { train: 'Training', val: 'Validation' },
  signals: { confidence: 'an unsure box', fragmentation: 'an object lost for one picture', camera_lidar: 'objects only the LiDAR saw', anomaly: 'unusual brightness or sharpness', vlm: 'an unusual scene' },
  classes: {
    Car: 'Car', Van: 'Van', Pedestrian: 'Pedestrian', Person: 'Sitting person', Person_sitting: 'Sitting person', Cyclist: 'Cyclist',
    Truck: 'Truck', Tram: 'Tram', Misc: 'Other object',
  },
  strategies: {
    'random-42': 'Random, seed 42', 'random-43': 'Random, seed 43', 'random-44': 'Random, seed 44',
    instability: 'Model unsure', novelty_diversity: 'New and diverse', log: 'Unusual frames in the log',
  },
  loop: {
    title: { eligible: 'The new model may replace the running one', rejected: 'The new model may not replace the running one yet', none: 'No new model has been judged yet' },
    note: 'The way from a picture worth learning from to a model in service',
    pick: 'Pick pictures', label: 'Label automatically', compare: 'Compare the ways to pick', gate: 'Promotion gate', nothing: 'Nothing yet',
    sets: (n) => `${n} sets of pictures`, newest: (d) => `The newest comes from ${d}`, noSets: 'No set of pictures yet',
    teacherGood: 'The teacher model is good enough', teacherBad: 'The teacher model is not good enough', noTeacher: 'No teacher model measured yet', teacherFine: 'Good enough for every class',
    precision: 'Labels that are right', covered: 'Objects labelled or masked', least: (what, found, need) => `${what}: ${found}, needs ${need}`,
    better: 'One way beats random', notBetter: 'No way is proven better than random', noComparison: 'No result yet', noComparisonWhy: 'Every seed of every way must be trained first',
    eligible: 'Eligible', rejected: 'Rejected', mayPromote: 'The owner may put the model into service', notRun: 'Not run yet', noModel: 'No model has been judged yet',
    open: (name) => `Open ${name}`,
    unusual: 'An unusual frame in the log', unusualNote: (score, sequence, frame, why) => `Unusual by ${score}${why ? `, because of ${why}` : ', from the brightness and sharpness in the log'}. This is the original picture, sequence ${sequence}, frame ${frame}`, openFrame: 'Open the frame',
    services: 'Services on this machine', up: 'Running', down: 'Off', serviceNames: {},
  },
  frames: {
    sequence: 'Sequence', frame: 'Frame', previous: 'Previous frame', next: 'Next frame', play: 'Play', pause: 'Pause', view: 'Show',
    views: { labels: 'Labels', model: 'Model', compare: 'Compare' }, noModel: 'To see what the model finds, start the server with --onnx',
    right: (n) => `${n} right`, missed: (n) => `${n} missed`, extra: (n) => `${n} extra`, unsaid: (n) => `${n} not judged`, split: (s) => `Tracking split: ${s.toLowerCase()}`, missedTag: 'Missed', extraTag: 'Extra',
    onlyThis: 'Not a score: the model may have learned from this very drive, and an extra object can be a real car that KITTI did not label',
    picture: (sequence, frame) => `Frame ${frame} of sequence ${sequence}`,
    above: (n) => `From above: ${n} objects around the vehicle`, aboveNote: 'Up is ahead, the grey area is the camera view',
    tracks: 'When each object is in view',
    trackButton: (name, from, to) => `${name}, frames ${from} to ${to}`,
    away: (d) => `${d} m away`, objects: 'Objects in this frame, nearest first', object: 'Object', distance: 'Distance', ahead: 'Ahead', left: 'To the left', toRight: 'To the right', size: 'Length × width × height', seen: 'In view', seenValue: (from, to) => `Frames ${from} to ${to}`,
    byModel: 'Model', found: 'Found', notFound: 'Missed', notTrained: 'The model does not know this class', noBox: 'No 3D box', none: 'No labelled object in this frame',
    absent: 'Not in this frame', overTime: 'Distance over time, metres', back: 'All objects in the frame',
  },
  gate: {
    note: 'A new model may only replace the running one when it meets every condition. The owner puts a model into service on the command line, not here.',
    none: 'No gate run yet', attempt: 'Gate run', eligible: 'Eligible', rejected: (n) => `Rejected, ${n} ${n === 1 ? 'condition' : 'conditions'} not met`, failed: (n) => `${n} ${n === 1 ? 'condition' : 'conditions'} not met`,
    conditions: 'Conditions', states: { good: 'Met', bad: 'Not met', none: 'Not measured' }, needs: (s) => `Needs: ${s}`,
    names: { fair: 'Fair comparison', labels: 'Source of the labels', gain: 'Gain of each seed', interval: '95% confidence interval', latency: 'Latency', carla: 'CARLA simulation', other: 'Other condition' },
    needed: {
      fair: 'at least 2 pairs, same data, same settings', labels: 'a person, or a teacher that passed its check', gain: 'mAP50 up 0.5 points or more per seed',
      interval: 'entirely above 0', latency: 'p99 within the budget', carla: 'run and passed', other: '',
    },
    pairs: (n) => `${n} ${n === 1 ? 'pair' : 'pairs'}`, seed: (s, v) => `Seed ${s}: ${v}`, budget: (list, ms) => `${list}, budget ${ms} ms`,
    passed: 'Met', noRefusal: 'No reason to refuse', noMeasure: 'Not measured in this gate run', range: (low, high) => `From ${low} to ${high}`,
    howMuch: 'How much better the new model is', measuredOn: (split, drives) => `Measured on ${split}${drives ? `, interval resampled over ${drives} drives` : ''}`,
    chart: 'Change of mAP50 for each seed against the old model', chartNote: 'Dots are seeds, the upright line is the mean, the pale bar is the confidence interval. The axis is the change of mAP50 in percentage points', need: (v) => `needs ${v}`,
    added: 'With frames from the log', table: 'mAP50 of each pair of models', head: ['Seed', 'Old model', 'New model', 'Change', 'Run'],
    persons: {
      name: 'Persons lost', state: 'Note only', least: (n, share) => `${n} or more (${share})`,
      usual: (mean, most) => `Another seed alone: ${mean}, at most ${most}`, noUsual: 'This gate run has nothing to compare it with',
    },
    reasons: {
      sources: { dataset_gt: 'Labels that came with the data set', fixture: 'Made-up labels for a trial' },
      source: (s) => `${s}, not an accepted source`, unknownSource: (s) => `Source "${s}"`,
      gain: (seed, v, need) => `Seed ${seed}: mAP50 changed by ${v} points, needs at least +${need}`,
      interval: (low, high) => `From ${low} to ${high}, no certain gain`, carla: 'The test in the simulator has not been run', carlaFailed: 'Failed the test in the simulator', carlaMixed: 'The seeds were tested on different simulator recordings', latency: 'Latency not measured',
      seedLatency: (seed) => `Seed ${seed}: latency not measured`, slow: (seed, ms, budget) => `Seed ${seed}: p99 latency ${ms} ms, budget ${budget} ms`,
    },
  },
  pictures: {
    none: 'No set of pictures yet', sets: 'Sets', any: (name) => `${name}: all`, clear: 'Clear', all: 'All', time: 'Time of day', weather: 'Weather', has: 'In the picture',
    times: { night: 'Night', daytime: 'Day', 'dawn/dusk': 'Dawn or dusk', undefined: 'Unknown' },
    weathers: { clear: 'Clear', overcast: 'Overcast', 'partly cloudy': 'Partly cloudy', rainy: 'Rain', snowy: 'Snow', foggy: 'Fog', undefined: 'Unknown' },
    against: 'Against random picking', randomIs: (v) => `random ${v}`, night: 'At night', wet: 'Rain or snow', people: 'Pedestrians per picture', empty: 'Pictures without objects',
    about: {
      instability: 'The model changes its mind when the picture is mirrored', novelty_diversity: 'Far from the pictures it already has, and from each other', log: 'Frames with a sign of difficulty while the system ran, like a dark or blurred picture, or an object that the LiDAR saw and the camera did not. Most unusual first. Shown here is the original picture',
      random: 'The baseline: picked by no criterion',
    },
    count: (n, all) => (n === all ? `${n} pictures` : `${n} of ${all} pictures`), boxes: 'Object boxes', pageSize: 'Picture size', small: 'Small', large: 'Large',
    scores: { instability: 'Unsure', novelty: 'New', score: 'Unusual' }, missing: 'This picture is not on this machine', noMatch: 'No picture matches the filter',
    pages: 'Pages', page: (a, b) => `Page ${a} of ${b}`, before: 'Previous page', after: 'Next page', previous: 'Previous picture', next: 'Next picture',
    alt: (name, objects) => `Picture ${name}${objects ? `: ${objects}` : ''}`, open: (name) => `View picture ${name}`, openFrame: (name) => `Open frame ${name}`, noObjects: 'No objects',
    objects: 'Objects', name: 'File name',
  },
  data: {
    note: 'Pictures taken one after another look almost the same. If they are in both the training and the validation split, the score cannot be trusted, so whole recordings always stay together.',
    sets: {
      kitti_object: { name: 'KITTI object', use: '2D and 3D detection', unit: 'drives', rule: 'The 3DOP split that KITTI papers share' },
      kitti_tracking: { name: 'KITTI tracking', use: 'Object tracking', unit: 'sequences', rule: 'A split of this project, the data set has none' },
      bdd100k: { name: 'BDD100K', use: 'Frame selection experiment', unit: 'recordings', rule: 'The official split of the data set' },
    },
    pictures: (n) => `${n} pictures`, groups: (n, unit) => `${n} ${unit}`, night: (v) => `${v} at night`, hash: 'Hash of the split', noHash: 'Not computed',
    shared: (n, unit) => `${n} ${unit} have pictures in both splits`, separate: (unit) => `No ${unit} in both splits`,
    sequences: 'Sequences of KITTI tracking', sequencesNote: 'The longer the bar, the more frames. Click one to open it', open: (name, frames) => `Sequence ${name}, ${frames} frames`,
  },
}

const TEXTS = { vi, en }
const KEY = 'apcl-language'
const listeners = new Set<() => void>()

/** The choice of the last visit, else the language of the browser. */
function first(): Language {
  try {
    const saved = localStorage.getItem(KEY)
    if (saved === 'vi' || saved === 'en') return saved
  } catch { /* storage can be forbidden */ }
  return navigator.languages.some((l) => l.toLowerCase().startsWith('vi')) ? 'vi' : 'en'
}

let current = first()
document.documentElement.lang = current

export function setLanguage(language: Language) {
  current = language
  document.documentElement.lang = language
  try { localStorage.setItem(KEY, language) } catch { /* the choice lasts until the page closes */ }
  listeners.forEach((changed) => changed())
}

const subscribe = (changed: () => void) => { listeners.add(changed); return () => { listeners.delete(changed) } }

/** Only the root uses this. When the language changes it renders again, and with it every component that calls `t()`. */
export const useLanguage = () => useSyncExternalStore(subscribe, () => current)
export const t = () => TEXTS[current]
export const locale = () => (current === 'vi' ? 'vi-VN' : 'en-GB')
