// Makes the tables of casacore_engines.zip, which python-casacore cannot make: it knows no scaled engines, and it has no
// way to say which table the forwarded columns are in.
//
//     g++ -std=c++20 -I<casacore> casacore_engines.cc -lcasa_tables -lcasa_casa && ./a.out <folder>
#include <casacore/tables/DataMan/ForwardCol.h>
#include <casacore/tables/DataMan/ForwardColRow.h>
#include <casacore/tables/DataMan/ScaledArrayEngine.h>
#include <casacore/tables/DataMan/ScaledComplexData.h>
#include <casacore/tables/DataMan/StManAipsIO.h>
#include <casacore/tables/Tables.h>
#include <filesystem>
using namespace casacore;

const IPosition cell(2, 4, 3);  // polarizations, channels

// Halves of whole numbers, so that nothing is lost when they are scaled.
Array<Float> floats(uInt row) {
  Array<Float> a(cell);
  indgen(a, Float(row) * 6 - 10, Float(0.5));
  return a;
}

Array<Complex> complexes(uInt row) {
  Array<Complex> a(cell);
  Float i = 0;
  for (auto& x : a) {
    x = Complex(row + i / 2, i / 2 - 8);
    i += 1;
  }
  return a;
}

int main(int, char** argv) {
  std::filesystem::current_path(argv[1]);
  {
    TableDesc d;
    d.addColumn(ArrayColumnDesc<Float>("FIXED"));
    d.addColumn(ArrayColumnDesc<Float>("BY_ROW", cell, ColumnDesc::FixedShape));
    d.addColumn(ArrayColumnDesc<Complex>("BOTH"));
    d.addColumn(ArrayColumnDesc<Complex>("BOTH_BY_ROW"));
    
    d.addColumn(ArrayColumnDesc<Short>("FIXED_STORED"));
    d.addColumn(ArrayColumnDesc<Int>("BY_ROW_STORED", cell, ColumnDesc::FixedShape));
    d.addColumn(ArrayColumnDesc<Short>("BOTH_STORED"));
    d.addColumn(ArrayColumnDesc<Short>("BOTH_BY_ROW_STORED"));
    d.addColumn(ScalarColumnDesc<Float>("SCALE"));
    d.addColumn(ScalarColumnDesc<Float>("OFFSET"));
    d.addColumn(ScalarColumnDesc<Complex>("SCALES"));
    d.addColumn(ScalarColumnDesc<Complex>("OFFSETS"));
    SetupNewTable setup("scaled", d, Table::New);
    ScaledArrayEngine<Float, Short> fixed("FIXED", "FIXED_STORED", 0.25, 3);
    ScaledArrayEngine<Float, Int> by_row("BY_ROW", "BY_ROW_STORED", "SCALE", "OFFSET");
    ScaledComplexData<Complex, Short> both("BOTH", "BOTH_STORED", Complex(0.25, 0.5), Complex(1, 2));
    ScaledComplexData<Complex, Short> both_by_row("BOTH_BY_ROW", "BOTH_BY_ROW_STORED", "SCALES", "OFFSETS");
    setup.bindColumn("FIXED", fixed);
    setup.bindColumn("BY_ROW", by_row);
    setup.bindColumn("BOTH", both);
    setup.bindColumn("BOTH_BY_ROW", both_by_row);
    Table t(setup, 4);
    ScalarColumn<Float> scale(t, "SCALE"), offset(t, "OFFSET");
    ScalarColumn<Complex> scales(t, "SCALES"), offsets(t, "OFFSETS");
    ArrayColumn<Float> a(t, "FIXED"), b(t, "BY_ROW");
    ArrayColumn<Complex> c(t, "BOTH"), e(t, "BOTH_BY_ROW");
    for (uInt row = 0; row < 4; ++row) {
      scale.put(row, 0.5 / (row + 1));
      offset.put(row, row);
      scales.put(row, Complex(0.5, 0.25));
      offsets.put(row, Complex(row, -2));
      a.put(row, floats(row));
      b.put(row, floats(row));
      c.put(row, complexes(row));
      e.put(row, complexes(row));
    }
  }
  {
    TableDesc d;
    d.addColumn(ArrayColumnDesc<Float>("DATA"));
    d.addColumn(ScalarColumnDesc<Int>("NUMBER"));
    d.addColumn(ScalarColumnDesc<String>("NAME"));
    SetupNewTable setup("original", d, Table::New);
    Table t(setup, 4);
    for (uInt row = 0; row < 4; ++row) {
      ArrayColumn<Float>(t, "DATA").put(row, floats(row));
      ScalarColumn<Int>(t, "NUMBER").put(row, 10 * row);
      ScalarColumn<String>(t, "NAME").put(row, "row " + String::toString(row));
    }
    SetupNewTable all("forwarded", d, Table::New);
    ForwardColumnEngine engine(t, "forward");
    all.bindAll(engine);
    Table forwarded(all, 4);
    d.addColumn(ScalarColumnDesc<uInt>("WHERE"));
    SetupNewTable some("indexed", d, Table::New);
    ForwardColumnIndexedRowEngine rows(t, "WHERE", "forward");
    some.bindAll(rows);
    StandardStMan standard;
    some.bindColumn("WHERE", standard);
    Table indexed(some, 6);
    ScalarColumn<uInt> where(indexed, "WHERE");
    for (uInt row = 0; row < 6; ++row) where.put(row, (7 * row + 2) % 4);
  }
  {
    TableDesc d;
    d.addColumn(ScalarColumnDesc<uShort>("SCALAR"));
    d.addColumn(ArrayColumnDesc<uShort>("DIRECT", cell, ColumnDesc::FixedShape));
    d.addColumn(ArrayColumnDesc<uShort>("INDIRECT"));
    SetupNewTable setup("oldest", d, Table::New);
    StManAipsIO manager;
    setup.bindAll(manager);
    Table t(setup, 4);
    for (uInt row = 0; row < 4; ++row) {
      Array<uShort> a(cell);
      indgen(a, uShort(65530 - 20 * row));
      ScalarColumn<uShort>(t, "SCALAR").put(row, 65535 - row);
      ArrayColumn<uShort>(t, "DIRECT").put(row, a);
      ArrayColumn<uShort>(t, "INDIRECT").put(row, a);
    }
  }
}
