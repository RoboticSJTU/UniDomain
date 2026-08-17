(define (problem problem_name)
       (:domain domain_name)
       (:objects
			block3 robot1 block4 block6 block7 block2 block5 block8 table1 block1
       )
       (:init
			(on block5 block6)
			(clear block1)
			(on block6 block2)
			(hand_free robot1)
			(on block7 block5)
			(on block3 block4)
			(on block2 block8)
			(on block8 block3)
			(table table1)
			(on block1 block7)
			(on_table block4 table1)
       )
       (:goal
            (and (on block1 block3) (on block3 block5) (on block5 block7) (on_table block7 table1) (on block2 block4) (on block4 block6) (on block6 block8) (on_table block8 table1) (clear block1) (clear block2))
       )
)
